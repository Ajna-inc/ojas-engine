//! Speech-model kernels beyond the shared ones: the log-mel frontend, the convolution
//! stem's patch gathers, and the one-token decoder step (embedding, self-attention over a
//! f16 cache, cross-attention over the window's encoded frames).
//!
//! Every position and length the decode step reads comes from device memory (`ctl`:
//! token, position, encoded frames), so one recorded graph serves every step.
//!
//! | entry              | buffers                                              | scalars                         |
//! |--------------------|------------------------------------------------------|---------------------------------|
//! | wh_mel_frames      | pcm, hann, cos_t, sin_t, filters, out                | n_samples, n_mel, from, frames  |
//! | wh_mel_max         | mel, out                                             | n                               |
//! | wh_mel_patch       | mel, mx, out                                         | n_mel, have, total_frames       |
//! | wh_patch_s2        | h, out                                               | d, frames_in, rows_out          |
//! | wh_add_pos         | x, pos                                               | n                               |
//! | wh_embed           | ctl, emb(half), dpos, x                              | d                               |
//! | wh_qkv_put         | qkv, bias, q, kc(half), vc(half), ctl                | d                               |
//! | wh_attn1           | q, K(half), V(half), out, ctl                        | hd, d, fixed, scale             |
//! | wh_attn1p          | qkv, bias, K(half), V(half), out, ctl                | hd, d, scale                    |
//! | wh_bias_gelu       | y, b                                                 | n                               |
//! | wh_resid_bias      | x, y, b                                              | n                               |
//! | wh_pick            | logits, ctl, out                                     | n, max_pos                      |

pub const NAMES: &[&str] = &[
    "wh_mel_frames", "wh_mel_max", "wh_mel_patch", "wh_patch_s2", "wh_add_pos", "wh_embed",
    "wh_qkv_put", "wh_attn1", "wh_attn1p", "wh_bias_gelu", "wh_resid_bias", "wh_pick",
    "wh_gemm_resid", "wh_gemm_gelu_h", "wh_gemm_qkv", "wh_gemm_h", "wh_gemm_pos", "wh_ln_h", "wh_mel_patch_h",
    "wh_patch_s2_h", "wh_gemm8_f32", "wh_gemm8_gelu_h", "wh_gemm8_qkv", "wh_gemm8_kv", "wh_ln_q", "wh_quant_f", "wh_quant_h", "wh_ln_qw", "wh_quant_fw", "wh_quant_hw", "wh_restore", "wh_attn_part", "wh_attn_merge",
    "wh_gemv8m_res", "wh_gemv8m_ln", "wh_gemv8m_ln_gelu", "wh_gemv8m_ln_bias", "wh_embed_m", "wh_qkv_put_m", "wh_setpos", "wh_attn_part_v", "wh_attn_merge_v", "wh_attn1_v", "wh_ln_rows", "wh_gemv8m", "wh_gemv8m_gelu", "wh_gemv8m_bias", "wh_attn_part_m", "wh_gemv8v_2", "wh_gemv8v_res_2", "wh_gemv8v_gelu_2", "wh_gemv8v_bias_2", "wh_gemv8v_4", "wh_gemv8v_res_4", "wh_gemv8v_gelu_4", "wh_gemv8v_bias_4", "wh_gemv8v_8", "wh_gemv8v_res_8", "wh_gemv8v_gelu_8", "wh_gemv8v_bias_8", "wh_embed_v", "wh_qkv_put_v", "wh_pick_rows", "wh_gemv8", "wh_gemv8_head", "wh_gemv8_res", "wh_gemv8_ln", "wh_gemv8_ln_gelu", "wh_gemv8_ln_bias",
];

/// Dynamic shared memory of the matmul entries: three stages of a 128 x 32 tile of each operand.
pub const GEMM_SHARED: u32 = 3 * 2 * 128 * 40 * 2;
/// The 8-bit matmul entries: three stages of 96 rows and 128 rows of 64 bytes.
pub const GEMM8_SHARED: u32 = 3 * (128 + 128) * 64;

pub const BODY: &str = r#"
#define WH_NFFT 400
#define WH_NFREQ 201
#define WH_HOP 160

// One block per frame: the windowed 400-point DFT as a product with the cos/sin tables
// (stored [n][freq] so a warp reads a row), the power spectrum, the mel filters, log10.
// The frame's samples are the signal reflected about sample 0 at its start and zero after
// its end, as the reference's centred STFT over a zero-padded window sees it.
extern "C" __global__ void __launch_bounds__(256) wh_mel_frames(const float* pcm, const float* hann,
    const float* cos_t, const float* sin_t, const float* filters, float* out,
    unsigned n_samples, unsigned n_mel, unsigned from, unsigned frames) {
    __shared__ float win[WH_NFFT];
    __shared__ float power[WH_NFREQ];
    unsigned f = from + blockIdx.x;
    if (blockIdx.x >= frames) return;
    for (unsigned i = threadIdx.x; i < WH_NFFT; i += blockDim.x) {
        long long idx = (long long)f * WH_HOP + i - WH_NFFT / 2;
        float s = 0.0f;
        if (idx < 0) idx = -idx;
        if ((unsigned long long)idx < n_samples) s = pcm[idx];
        win[i] = s * hann[i];
    }
    __syncthreads();
    for (unsigned k = threadIdx.x; k < WH_NFREQ; k += blockDim.x) {
        float re = 0.0f, im = 0.0f;
        for (unsigned n = 0; n < WH_NFFT; n++) {
            float w = win[n];
            re += w * cos_t[n * WH_NFREQ + k];
            im -= w * sin_t[n * WH_NFREQ + k];
        }
        power[k] = re * re + im * im;
    }
    __syncthreads();
    for (unsigned m = threadIdx.x; m < n_mel; m += blockDim.x) {
        const float* fr = filters + (unsigned long long)m * WH_NFREQ;
        float acc = 0.0f;
        for (unsigned k = 0; k < WH_NFREQ; k++) acc += fr[k] * power[k];
        out[(unsigned long long)f * n_mel + m] = log10f(fmaxf(acc, 1e-10f));
    }
}

// Maximum of n floats into out[0]; one block.
extern "C" __global__ void __launch_bounds__(1024) wh_mel_max(const float* mel, float* out, unsigned n) {
    __shared__ float part[1024];
    float m = -3.0e38f;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, mel[i]);
    part[threadIdx.x] = m; __syncthreads();
    for (unsigned off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) part[threadIdx.x] = fmaxf(part[threadIdx.x], part[threadIdx.x + off]);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = part[0];
}

// The first convolution's input: row t holds the three frames t-1, t, t+1 (zero outside
// 0..total) side by side, each normalised as (max(x, mx-8) + 4) / 4. Frames at or past `have`
// are the silence value, log10(1e-10).
extern "C" __global__ void wh_mel_patch(const float* mel, const float* mx, float* out,
    unsigned n_mel, unsigned have, unsigned total) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (unsigned long long)total * 3 * n_mel) return;
    unsigned t = (unsigned)(g / (3 * n_mel)), r = (unsigned)(g % (3 * n_mel));
    unsigned kk = r / n_mel, c = r % n_mel;
    long long s = (long long)t + kk - 1;
    float v = 0.0f;
    if (s >= 0 && s < total) {
        float x = (unsigned)s < have ? mel[(unsigned long long)s * n_mel + c] : -10.0f;
        v = (fmaxf(x, mx[0] - 8.0f) + 4.0f) / 4.0f;
    }
    out[g] = v;
}

// The second convolution's input (stride 2, padding 1): row t holds rows 2t-1, 2t, 2t+1 of h.
extern "C" __global__ void wh_patch_s2(const float* h, float* out, unsigned d, unsigned frames_in,
    unsigned rows_out) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (unsigned long long)rows_out * 3 * d) return;
    unsigned t = (unsigned)(g / (3 * d)), r = (unsigned)(g % (3 * d));
    unsigned kk = r / d, c = r % d;
    long long s = 2LL * t + kk - 1;
    out[g] = (s >= 0 && s < frames_in) ? h[(unsigned long long)s * d + c] : 0.0f;
}

extern "C" __global__ void wh_add_pos(float* x, const float* pos, unsigned n) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g < n) x[g] += pos[g];
}

// ctl = [token, position, encoded frames, picks so far, 1 once the end token was picked]
extern "C" __global__ void wh_embed(const int* ctl, const __half* emb, const float* dpos, float* x, unsigned d) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    x[i] = __half2float(emb[(unsigned long long)ctl[0] * d + i]) + dpos[(unsigned long long)ctl[1] * d + i];
}

// qkv[3d] (+ bias) -> q[d] and the K, V rows of this position in the f16 cache.
extern "C" __global__ void wh_qkv_put(const float* qkv, const float* bias, float* q, __half* kc, __half* vc,
    const int* ctl, unsigned d) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    unsigned long long at = (unsigned long long)ctl[1] * d + i;
    q[i] = qkv[i] + bias[i];
    kc[at] = __float2half(qkv[d + i] + bias[d + i]);
    vc[at] = __float2half(qkv[2 * d + i] + bias[2 * d + i]);
}

// One query row against `len` cached keys, one block per head; len = fixed, or position + 1
// when fixed is 0, or the window's encoded frames when fixed is 1. A thread owns a key for
// the scores (16-byte loads of its row, the query in shared memory) and a warp owns a value
// row for the weighted sum, a lane two of its dims. Head width a multiple of 8, at most 64.
// With PUT the query comes from the fused projection `q` (q, k, v rows of d, `bias` the same length) and the head's
// slice of this position's key and value is written into `Kw` and `Vw` first, as wh_qkv_put does.
template <bool PUT>
__device__ __forceinline__ void wh_attn1_impl(const float* q, const float* bias, const __half* K, const __half* V, __half* Kw, __half* Vw,
    float* out, const int* ctl, unsigned hd, unsigned d, unsigned fixed, float scale) {
    __shared__ float sc[1536];
    __shared__ float qs[64];
    __shared__ float red[8];
    __shared__ float part[8][64];
    unsigned len = fixed >= 0x80000000u ? (unsigned)ctl[1] + (fixed & 0xffffu) + 1u : (fixed > 1 ? fixed : (fixed == 1 ? (unsigned)ctl[2] : (unsigned)ctl[1] + 1));
    unsigned h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x < hd) {
        unsigned long long i = (unsigned long long)h * hd + threadIdx.x;
        if (PUT) {
            qs[threadIdx.x] = (q[i] + bias[i]) * scale;
            unsigned long long at = (unsigned long long)ctl[1] * d + i;
            Kw[at] = __float2half(q[d + i] + bias[d + i]);
            Vw[at] = __float2half(q[2 * d + i] + bias[2 * d + i]);
        } else {
            qs[threadIdx.x] = q[i] * scale;
        }
    }
    __syncthreads();
    float mx = -3.0e38f;
    for (unsigned u = threadIdx.x; u < len; u += 256) {
        const uint4* kp = (const uint4*)(K + (unsigned long long)u * d + (unsigned long long)h * hd);
        float s = 0.0f;
        #pragma unroll
        for (unsigned j = 0; j < 8; j++) {
            if (j * 8 >= hd) break;
            uint4 v = kp[j];
            const __half2* hp = (const __half2*)&v;
            #pragma unroll
            for (unsigned i = 0; i < 4; i++) {
                float2 f = __half22float2(hp[i]);
                s += qs[j * 8 + 2 * i] * f.x + qs[j * 8 + 2 * i + 1] * f.y;
            }
        }
        sc[u] = s;
        mx = fmaxf(mx, s);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; i++) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float den = 0.0f;
    for (unsigned u = threadIdx.x; u < len; u += 256) { float e = __expf(sc[u] - mx); sc[u] = e; den += e; }
    for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
    if (lane == 0) red[warp] = den;
    __syncthreads();
    den = 0.0f;
    for (int i = 0; i < 8; i++) den += red[i];
    float a0 = 0.0f, a1 = 0.0f;
    if (2 * lane < hd) {
        const __half* vp = V + (unsigned long long)h * hd + 2 * lane;
        #pragma unroll 4
        for (unsigned u = warp; u < len; u += 8) {
            float2 f = __half22float2(*(const __half2*)(vp + (unsigned long long)u * d));
            float e = sc[u];
            a0 += e * f.x; a1 += e * f.y;
        }
    }
    part[warp][2 * lane] = a0;
    part[warp][2 * lane + 1] = a1;
    __syncthreads();
    if (threadIdx.x < hd) {
        float t = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) t += part[w][threadIdx.x];
        out[(unsigned long long)h * hd + threadIdx.x] = t / den;
    }
}

// The verifier's rows: grid [heads, rows]; row z attends to the cache up to position ctl[1] + z.
extern "C" __global__ void __launch_bounds__(256) wh_attn1_v(const float* q, const __half* K, const __half* V,
    float* out, const int* ctl, unsigned hd, unsigned d, float scale) {
    wh_attn1_impl<false>(q + (unsigned long long)blockIdx.y * d, nullptr, K, V, nullptr, nullptr, out + (unsigned long long)blockIdx.y * d, ctl, hd, d, 0x80000000u | blockIdx.y, scale);
}
extern "C" __global__ void __launch_bounds__(256) wh_attn1(const float* q, const __half* K, const __half* V,
    float* out, const int* ctl, unsigned hd, unsigned d, unsigned fixed, float scale) {
    wh_attn1_impl<false>(q, nullptr, K, V, nullptr, nullptr, out, ctl, hd, d, fixed, scale);
}
extern "C" __global__ void __launch_bounds__(256) wh_attn1p(const float* qkv, const float* bias, __half* K, __half* V,
    float* out, const int* ctl, unsigned hd, unsigned d, float scale) {
    wh_attn1_impl<true>(qkv, bias, K, V, K, V, out, ctl, hd, d, 0u, scale);
}

// The cross attention over the window's frames in key chunks of at most 96, one block each,
// so the whole card reads the keys and values: grid [heads, chunks]. A chunk leaves its
// unnormalised weighted values, its maximum score and its sum of weights in `part`
// (hd + 2 floats); wh_attn_merge joins the chunks of a head.
__device__ __forceinline__ void wh_attn_part_b(const float* q, const __half* K, const __half* V,
    float* part, const int* ctl, unsigned hd, unsigned d, unsigned chunk, float scale) {
    __shared__ float sc[96];
    __shared__ float qs[64];
    __shared__ float red[4];
    __shared__ float pv[4][64];
    unsigned len = (unsigned)ctl[2];
    unsigned h = blockIdx.x, c = blockIdx.y, nch = gridDim.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned lo = min(c * chunk, len), hi = min(lo + chunk, len);
    if (threadIdx.x < hd) qs[threadIdx.x] = q[(unsigned long long)h * hd + threadIdx.x] * scale;
    __syncthreads();
    float mx = -3.0e38f;
    for (unsigned u = lo + threadIdx.x; u < hi; u += 128) {
        const uint4* kp = (const uint4*)(K + (unsigned long long)u * d + (unsigned long long)h * hd);
        float s = 0.0f;
        #pragma unroll
        for (unsigned j = 0; j < 8; j++) {
            if (j * 8 >= hd) break;
            uint4 v = kp[j];
            const __half2* hp = (const __half2*)&v;
            #pragma unroll
            for (unsigned i = 0; i < 4; i++) {
                float2 f = __half22float2(hp[i]);
                s += qs[j * 8 + 2 * i] * f.x + qs[j * 8 + 2 * i + 1] * f.y;
            }
        }
        sc[u - lo] = s;
        mx = fmaxf(mx, s);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float den = 0.0f;
    for (unsigned u = lo + threadIdx.x; u < hi; u += 128) { float e = __expf(sc[u - lo] - mx); sc[u - lo] = e; den += e; }
    for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
    if (lane == 0) red[warp] = den;
    __syncthreads();
    den = red[0] + red[1] + red[2] + red[3];
    float a0 = 0.0f, a1 = 0.0f;
    if (2 * lane < hd) {
        const __half* vp = V + (unsigned long long)h * hd + 2 * lane;
        #pragma unroll 4
        for (unsigned u = lo + warp; u < hi; u += 4) {
            float2 f = __half22float2(*(const __half2*)(vp + (unsigned long long)u * d));
            float e = sc[u - lo];
            a0 += e * f.x; a1 += e * f.y;
        }
    }
    pv[warp][2 * lane] = a0;
    pv[warp][2 * lane + 1] = a1;
    __syncthreads();
    float* o = part + ((unsigned long long)h * nch + c) * (hd + 2);
    if (threadIdx.x < hd) o[threadIdx.x] = pv[0][threadIdx.x] + pv[1][threadIdx.x] + pv[2][threadIdx.x] + pv[3][threadIdx.x];
    if (threadIdx.x == 0) { o[hd] = mx; o[hd + 1] = den; }
}

extern "C" __global__ void __launch_bounds__(128) wh_attn_part(const float* q, const __half* K, const __half* V,
    float* part, const int* ctl, unsigned hd, unsigned d, unsigned chunk, float scale) {
    wh_attn_part_b(q, K, V, part, ctl, hd, d, chunk, scale);
}
// The verifier's rows: grid [heads, chunks, rows], row z reads q row z and fills the part rows of its own.
extern "C" __global__ void __launch_bounds__(128) wh_attn_part_v(const float* q, const __half* K, const __half* V,
    float* part, const int* ctl, unsigned hd, unsigned d, unsigned chunk, float scale) {
    wh_attn_part_b(q + (unsigned long long)blockIdx.z * d, K, V, part + (unsigned long long)blockIdx.z * (d / hd) * gridDim.y * (hd + 2), ctl, hd, d, chunk, scale);
}
// Joins the chunks of wh_attn_part: grid [heads], one thread a dimension.
__device__ __forceinline__ void wh_attn_merge_b(const float* part, float* out, unsigned hd, unsigned nch) {
    unsigned h = blockIdx.x, i = threadIdx.x;
    const float* p = part + (unsigned long long)h * nch * (hd + 2);
    float mx = -3.0e38f;
    for (unsigned c = 0; c < nch; c++) mx = fmaxf(mx, p[c * (hd + 2) + hd]);
    float den = 0.0f, acc = 0.0f;
    for (unsigned c = 0; c < nch; c++) {
        float w = __expf(p[c * (hd + 2) + hd] - mx);
        den += w * p[c * (hd + 2) + hd + 1];
        if (i < hd) acc += w * p[c * (hd + 2) + i];
    }
    if (i < hd) out[(unsigned long long)h * hd + i] = acc / den;
}
extern "C" __global__ void __launch_bounds__(64) wh_attn_merge(const float* part, float* out, unsigned hd, unsigned nch) {
    wh_attn_merge_b(part, out, hd, nch);
}
extern "C" __global__ void __launch_bounds__(64) wh_attn_merge_v(const float* part, float* out, unsigned hd, unsigned nch) {
    wh_attn_merge_b(part + (unsigned long long)blockIdx.y * gridDim.x * nch * (hd + 2), out + (unsigned long long)blockIdx.y * gridDim.x * hd, hd, nch);
}

// the exact GELU, 0.5 g (1 + erf(g / sqrt 2)), as the reference model evaluates it
__device__ __forceinline__ float wh_gelu(float g) {
    return 0.5f * g * (1.0f + erff(g * 0.70710678118f));
}

// y = x . W^T over int8 rows with one f32 scale a row (weights only: x stays f32), a warp a
// row, 8 rows a block; K a multiple of 16. Epilogues: plain; x += y + b (the residual add);
// gelu(y + b); y + b. With LN the row x is first normalised by the LayerNorm lw, lb (K = 1280
// at most): every block does that itself, which costs less than a launch. Steps after the end
// token (ctl[4]) do nothing.
// One row of at most 1280 through the LayerNorm lw, lb into shared memory (256 threads).
__device__ __forceinline__ void wh_ln_smem(const float* x, float* dst, const float* lw, const float* lb, int K, float* red) {
    float t[5], sm = 0.0f;
    #pragma unroll
    for (int j = 0; j < 5; j++) { int i = threadIdx.x + 256 * j; t[j] = i < K ? x[i] : 0.0f; sm += t[j]; }
    for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sm;
    __syncthreads();
    float mean = 0.0f;
    for (int i = 0; i < 8; i++) mean += red[i];
    mean /= (float)K;
    __syncthreads();
    float sv = 0.0f;
    #pragma unroll
    for (int j = 0; j < 5; j++) { int i = threadIdx.x + 256 * j; if (i < K) { float dv = t[j] - mean; sv += dv * dv; } }
    for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sv;
    __syncthreads();
    float var = 0.0f;
    for (int i = 0; i < 8; i++) var += red[i];
    const float inv = rsqrtf(var / (float)K + 1e-5f);
    #pragma unroll
    for (int j = 0; j < 5; j++) { int i = threadIdx.x + 256 * j; if (i < K) dst[i] = (t[j] - mean) * inv * lw[i] + lb[i]; }
    __syncthreads();
}

__device__ __forceinline__ uint4 wh_ld16(const uint4* p) {
    uint4 h;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(h.x), "=r"(h.y), "=r"(h.z), "=r"(h.w) : "l"(p));
    return h;
}

// y[n] (+)= x . w[n] * scale: a warp a row of 8-bit weights, the row read in groups of four 16-byte chunks per lane
// that are all in flight before the first is used (and, for the entries with a layer norm, before the norm of x is
// done). Each block also asks the L2 for its share of `pf`, the weights of the matrix the next launch reads, so
// that launch finds them near. The sums run in the order of the chunks, as before.
template <int EPI, bool LN>
__device__ __forceinline__ void wh_gv8(const float* x, const signed char* w, const float* ws, const float* b,
    float* y, const int* ctl, const float* lw, const float* lb, int K, int N, const char* pf, unsigned pfn) {
    // ctl[5]: a prompt token before the last one, whose next-token logits nobody reads
    if (ctl[4] || (EPI == 4 && ctl[5])) return;
    __shared__ float sxn[1280];
    __shared__ float red[8];
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const bool live = n < N;
    const int K16 = K >> 4;
    const uint4* row = (const uint4*)(w + (long long)(live ? n : 0) * K);
    if (pfn) {
        const unsigned chunk = ((pfn + gridDim.x - 1) / gridDim.x + 127u) & ~127u;
        const unsigned base = blockIdx.x * chunk;
        for (unsigned off = threadIdx.x * 128u; off < chunk && base + off < pfn; off += 256u * 128u)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf + base + off));
    }
    uint4 h[4] = {};
    #pragma unroll
    for (int j = 0; j < 4; j++) { int c = lane + 32 * j; if (live && c < K16) h[j] = wh_ld16(row + c); }
    if (LN) { wh_ln_smem(x, sxn, lw, lb, K, red); x = sxn; }
    float s = 0.0f;
    for (int base = 0; base < K16; base += 128) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int c = base + lane + 32 * j;
            if (c < K16) {
                const float4* xp = (const float4*)(x + 16 * c);
                const signed char* q = (const signed char*)&h[j];
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    float4 xv = xp[t];
                    s = fmaf((float)q[4 * t], xv.x, s); s = fmaf((float)q[4 * t + 1], xv.y, s);
                    s = fmaf((float)q[4 * t + 2], xv.z, s); s = fmaf((float)q[4 * t + 3], xv.w, s);
                }
            }
        }
        if (base + 128 < K16) {
            #pragma unroll
            for (int j = 0; j < 4; j++) { int c = base + 128 + lane + 32 * j; if (live && c < K16) h[j] = wh_ld16(row + c); }
        }
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (live && lane == 0) {
        float v = s * ws[n];
        if (EPI == 1) y[n] += v + b[n];
        else if (EPI == 2) y[n] = wh_gelu(v + b[n]);
        else if (EPI == 3) y[n] = v + b[n];
        else y[n] = v;
    }
}
// wh_gv8 over M rows of x (at most 8) with the weights read once: y[M][N].
template <int EPI, bool LN>
__device__ __forceinline__ void wh_gv8m(const float* x, const signed char* w, const float* ws, const float* b,
    float* y, const float* lw, const float* lb, int K, int N, int M) {
    __shared__ float sxn[8 * 1280];
    __shared__ float red[8];
    if (LN) {
        for (int r = 0; r < M; r++) wh_ln_smem(x + (long long)r * K, sxn + r * K, lw, lb, K, red);
        x = sxn;
    }
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (n >= N) return;
    const uint4* row = (const uint4*)(w + (long long)n * K);
    const int K16 = K >> 4;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) s[r] = 0.0f;
    for (int c = lane; c < K16; c += 32) {
        uint4 v;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(row + c));
        const signed char* q = (const signed char*)&v;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            if (r < M) {
                const float4* xp = (const float4*)(x + (long long)r * K + 16 * c);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    float4 xv = xp[j];
                    s[r] = fmaf((float)q[4 * j], xv.x, s[r]); s[r] = fmaf((float)q[4 * j + 1], xv.y, s[r]);
                    s[r] = fmaf((float)q[4 * j + 2], xv.z, s[r]); s[r] = fmaf((float)q[4 * j + 3], xv.w, s[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        for (int o = 16; o > 0; o >>= 1) s[r] += __shfl_xor_sync(0xffffffffu, s[r], o);
        if (lane == 0 && r < M) {
            float v = s[r] * ws[n];
            float* yp = y + (long long)r * N + n;
            if (EPI == 1) *yp += v + b[n];
            else if (EPI == 2) *yp = wh_gelu(v + b[n]);
            else if (EPI == 3) *yp = v + b[n];
            else *yp = v;
        }
    }
}
#define WH_GV8M_ENTRY(NAME, EPI, LN) extern "C" __global__ void __launch_bounds__(256) NAME(const float* x, \
    const signed char* w, const float* ws, const float* b, float* y, const float* lw, const float* lb, \
    int K, int N, int M) { wh_gv8m<EPI, LN>(x, w, ws, b, y, lw, lb, K, N, M); }
WH_GV8M_ENTRY(wh_gemv8m_res, 1, false)
WH_GV8M_ENTRY(wh_gemv8m, 0, false)
WH_GV8M_ENTRY(wh_gemv8m_gelu, 2, false)
WH_GV8M_ENTRY(wh_gemv8m_bias, 3, false)
WH_GV8M_ENTRY(wh_gemv8m_ln, 0, true)
WH_GV8M_ENTRY(wh_gemv8m_ln_gelu, 2, true)
WH_GV8M_ENTRY(wh_gemv8m_ln_bias, 3, true)

// The prompt's rows: embeddings of the tokens in ctl[8..], positions 0, 1, ...
extern "C" __global__ void wh_embed_m(const int* ctl, const __half* emb, const float* dpos, float* x, unsigned d) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= d) return;
    x[(unsigned long long)r * d + i] = __half2float(emb[(unsigned long long)ctl[8 + r] * d + i]) + dpos[(unsigned long long)r * d + i];
}

// wh_qkv_put for the prompt's rows (positions 0, 1, ...): qkv[r][3d] -> q[r][d] and cache row r.
extern "C" __global__ void wh_qkv_put_m(const float* qkv, const float* bias, float* q, __half* kc, __half* vc, unsigned d) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= d) return;
    const float* row = qkv + (unsigned long long)r * 3 * d;
    unsigned long long at = (unsigned long long)r * d + i;
    q[at] = row[i] + bias[i];
    kc[at] = __float2half(row[d + i] + bias[d + i]);
    vc[at] = __float2half(row[2 * d + i] + bias[2 * d + i]);
}

// LayerNorm of rows, one block a row, into a buffer: the arithmetic of the norm that the single-row kernels do themselves.
extern "C" __global__ void __launch_bounds__(256) wh_ln_rows(const float* x, const float* lw, const float* lb, float* y, int K) {
    __shared__ float sxn[1280];
    __shared__ float red[8];
    wh_ln_smem(x + (unsigned long long)blockIdx.x * K, sxn, lw, lb, K, red);
    for (int i = threadIdx.x; i < K; i += 256) y[(unsigned long long)blockIdx.x * K + i] = sxn[i];
}

__device__ __forceinline__ float2 wh_u2f2(unsigned u) { __half2 h; *(unsigned*)&h = u; return __half22float2(h); }
// The verifier's cross attention: grid [heads, chunks], every block takes all `m` query rows against its chunk, so each
// key and value row is read once. Row r's arithmetic is that of wh_attn_part; its parts land at part + r * heads * chunks * (hd + 2).
extern "C" __global__ void __launch_bounds__(128) wh_attn_part_m(const float* q, const __half* K, const __half* V,
    float* part, const int* ctl, unsigned hd, unsigned d, unsigned chunk, float scale, unsigned m) {
    __shared__ float sc[8][96];
    __shared__ float qs[8][64];
    __shared__ float red[8][4];
    __shared__ float mxs[8];
    __shared__ float rd[8][4];
    __shared__ float pv[4][8][64];
    unsigned len = (unsigned)ctl[2];
    unsigned h = blockIdx.x, c = blockIdx.y, nch = gridDim.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned lo = min(c * chunk, len), hi = min(lo + chunk, len);
    for (unsigned r = 0; r < m; r++)
        if (threadIdx.x < hd) qs[r][threadIdx.x] = q[(unsigned long long)r * d + (unsigned long long)h * hd + threadIdx.x] * scale;
    __syncthreads();
    const unsigned u = lo + threadIdx.x;
    const bool live = u < hi;
    uint4 kv[8];
    if (live) {
        const uint4* kp = (const uint4*)(K + (unsigned long long)u * d + (unsigned long long)h * hd);
        #pragma unroll
        for (unsigned j = 0; j < 8; j++) if (j * 8 < hd) kv[j] = kp[j];
    }
    #pragma unroll 1
    for (unsigned r = 0; r < m; r++) {
        float s = 0.0f, mx = -3.0e38f;
        if (live) {
            #pragma unroll
            for (unsigned j = 0; j < 8; j++) {
                if (j * 8 >= hd) break;
                const unsigned vw[4] = {kv[j].x, kv[j].y, kv[j].z, kv[j].w};
                #pragma unroll
                for (unsigned i = 0; i < 4; i++) {
                    float2 f = wh_u2f2(vw[i]);
                    s += qs[r][j * 8 + 2 * i] * f.x + qs[r][j * 8 + 2 * i + 1] * f.y;
                }
            }
            sc[r][u - lo] = s;
            mx = s;
        }
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) red[r][warp] = mx;
    }
    __syncthreads();
    #pragma unroll 1
    for (unsigned r = 0; r < m; r++) {
        float mx = fmaxf(fmaxf(red[r][0], red[r][1]), fmaxf(red[r][2], red[r][3]));
        float den = 0.0f;
        if (live) { float e = __expf(sc[r][u - lo] - mx); sc[r][u - lo] = e; den = e; }
        for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
        __syncwarp();
        if (lane == 0) rd[r][warp] = den;
        if (threadIdx.x == 0) mxs[r] = mx;
    }
    __syncthreads();
    float a0[8], a1[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { a0[r] = 0.0f; a1[r] = 0.0f; }
    if (2 * lane < hd) {
        const __half* vp = V + (unsigned long long)h * hd + 2 * lane;
        #pragma unroll 2
        for (unsigned uu = lo + warp; uu < hi; uu += 4) {
            float2 f = __half22float2(*(const __half2*)(vp + (unsigned long long)uu * d));
            #pragma unroll
            for (int r = 0; r < 8; r++) if (r < (int)m) { float e = sc[r][uu - lo]; a0[r] += e * f.x; a1[r] += e * f.y; }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; r++) { pv[warp][r][2 * lane] = a0[r]; pv[warp][r][2 * lane + 1] = a1[r]; }
    __syncthreads();
    for (unsigned r = 0; r < m; r++) {
        float* o = part + (unsigned long long)r * gridDim.x * nch * (hd + 2) + ((unsigned long long)h * nch + c) * (hd + 2);
        if (threadIdx.x < hd) o[threadIdx.x] = pv[0][r][threadIdx.x] + pv[1][r][threadIdx.x] + pv[2][r][threadIdx.x] + pv[3][r][threadIdx.x];
        if (threadIdx.x == 0) { o[hd] = mxs[r]; o[hd + 1] = rd[r][0] + rd[r][1] + rd[r][2] + rd[r][3]; }
    }
}

// y = x . W^T over `m` rows (at most MM) of x, int8 weights, one scale a row. A warp takes four rows of W and reads each
// piece of x once for all four; a block of 4 warps is 16 rows. The rows of x go through shared memory in tiles of 64
// 16-value pieces, laid out so that a warp's reads (one piece a lane) meet no bank twice. Every sum runs over the pieces in
// the order of wh_gv8m (lane l: pieces l, l + 32, ...). EPI: 0 plain, 1 x += y + b, 2 gelu(y + b), 3 y + b.
template <int EPI, int MM, int TC>
__device__ __forceinline__ void wh_gv8v(const float* x, const signed char* w, const float* ws, const float* b, float* y, int K, int N, int M) {
    constexpr int JT = TC / 32;
    __shared__ float4 xs[MM][TC * 9 / 2];
    const int warp = threadIdx.x >> 5, n0 = (blockIdx.x * 4 + warp) * 4, lane = threadIdx.x & 31, K16 = K >> 4;
    const bool live = n0 < N;
    const uint4* rows[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) rows[i] = (const uint4*)(w + (long long)min(min(n0 + i, N - 1), N - 1) * K);
    float s[4][MM];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int r = 0; r < MM; r++) s[i][r] = 0.0f;
    uint4 h[JT][4];
    #pragma unroll
    for (int j = 0; j < JT; j++)
        #pragma unroll
        for (int i = 0; i < 4; i++) { int c = lane + 32 * j; if (live && c < K16) h[j][i] = wh_ld16(rows[i] + c); }
    for (int base = 0; base < K16; base += TC) {
        __syncthreads();
        for (int r = 0; r < MM; r++) {
            if (r < M) {
                const float4* src = (const float4*)(x + (long long)r * K + 16 * base);
                const int nf = min(TC, K16 - base) * 4;
                for (int f = threadIdx.x; f < nf; f += 128) { int cl = f >> 2; xs[r][cl * 4 + (cl >> 1) + (f & 3)] = src[f]; }
            }
        }
        __syncthreads();
        uint4 cur[JT][4];
        #pragma unroll
        for (int j = 0; j < JT; j++)
            #pragma unroll
            for (int i = 0; i < 4; i++) cur[j][i] = h[j][i];
        if (base + TC < K16) {
            #pragma unroll
            for (int j = 0; j < JT; j++)
                #pragma unroll
                for (int i = 0; i < 4; i++) { int c = base + TC + lane + 32 * j; if (live && c < K16) h[j][i] = wh_ld16(rows[i] + c); }
        }
        #pragma unroll
        for (int j = 0; j < JT; j++) {
            const int cl = lane + 32 * j;
            if (live && base + cl < K16) {
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    float wf[4][4];
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const signed char* q = (const signed char*)&cur[j][i];
                        #pragma unroll
                        for (int e = 0; e < 4; e++) wf[i][e] = (float)q[4 * t + e];
                    }
                    #pragma unroll
                    for (int r = 0; r < MM; r++) {
                        if (r < M) {
                            float4 xv = xs[r][cl * 4 + (cl >> 1) + t];
                            #pragma unroll
                            for (int i = 0; i < 4; i++) {
                                s[i][r] = fmaf(wf[i][0], xv.x, s[i][r]); s[i][r] = fmaf(wf[i][1], xv.y, s[i][r]);
                                s[i][r] = fmaf(wf[i][2], xv.z, s[i][r]); s[i][r] = fmaf(wf[i][3], xv.w, s[i][r]);
                            }
                        }
                    }
                }
            }
        }
    }
    if (!live) return;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int r = 0; r < MM; r++) {
            for (int o = 16; o > 0; o >>= 1) s[i][r] += __shfl_xor_sync(0xffffffffu, s[i][r], o);
            const int n = n0 + i;
            if (lane == 0 && r < M && n < N) {
                float v = s[i][r] * ws[n];
                float* yp = y + (long long)r * N + n;
                if (EPI == 1) *yp += v + b[n];
                else if (EPI == 2) *yp = wh_gelu(v + b[n]);
                else if (EPI == 3) *yp = v + b[n];
                else *yp = v;
            }
        }
    }
}
#define WH_GV8V_ENTRY(NAME, EPI, MM, TC) extern "C" __global__ void __launch_bounds__(128) NAME(const float* x, const signed char* w, const float* ws, \
    const float* b, float* y, int K, int N, int M) { wh_gv8v<EPI, MM, TC>(x, w, ws, b, y, K, N, M); }
#define WH_GV8V_SET(MM, TC) WH_GV8V_ENTRY(wh_gemv8v_##MM, 0, MM, TC) WH_GV8V_ENTRY(wh_gemv8v_res_##MM, 1, MM, TC) \
    WH_GV8V_ENTRY(wh_gemv8v_gelu_##MM, 2, MM, TC) WH_GV8V_ENTRY(wh_gemv8v_bias_##MM, 3, MM, TC)
WH_GV8V_SET(2, 128)
WH_GV8V_SET(4, 128)
WH_GV8V_SET(8, 64)
extern "C" __global__ void wh_setpos(int* ctl, unsigned pos) { ctl[1] = (int)pos; }

// The verifier's rows: tokens in ctl[8..] at positions ctl[1], ctl[1] + 1, ...
extern "C" __global__ void wh_embed_v(const int* ctl, const __half* emb, const float* dpos, float* x, unsigned d) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= d) return;
    x[(unsigned long long)r * d + i] = __half2float(emb[(unsigned long long)ctl[8 + r] * d + i]) + dpos[(unsigned long long)(ctl[1] + r) * d + i];
}
extern "C" __global__ void wh_qkv_put_v(const float* qkv, const float* bias, float* q, __half* kc, __half* vc, const int* ctl, unsigned d) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= d) return;
    const float* row = qkv + (unsigned long long)r * 3 * d;
    unsigned long long at = (unsigned long long)(ctl[1] + r) * d + i;
    q[(unsigned long long)r * d + i] = row[i] + bias[i];
    kc[at] = __float2half(row[d + i] + bias[d + i]);
    vc[at] = __float2half(row[2 * d + i] + bias[2 * d + i]);
}
// One pick a row of the verifier's logits: the same choice and score as wh_pick (lowest index among equals).
extern "C" __global__ void __launch_bounds__(1024) wh_pick_rows(const float* logits, float* out, unsigned n, unsigned vocab) {
    __shared__ float rv[32];
    __shared__ int ri[32];
    __shared__ float best_s;
    const float* lg = logits + (unsigned long long)blockIdx.x * vocab;
    float bv = -3.0e38f; int bi = 0;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        float v = lg[i];
        if (v > bv) { bv = v; bi = (int)i; }
    }
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { rv[warp] = bv; ri[warp] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = rv[0]; int i = ri[0];
        for (unsigned w = 1; w < blockDim.x / 32; w++) if (rv[w] > v || (rv[w] == v && ri[w] < i)) { v = rv[w]; i = ri[w]; }
        rv[0] = v; ri[0] = i; best_s = v;
    }
    __syncthreads();
    float best = best_s, sum = 0.0f;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) sum += expf(lg[i] - best);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __syncthreads();
    if (lane == 0) rv[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (unsigned w = 0; w < blockDim.x / 32; w++) t += rv[w];
        out[2 * blockIdx.x] = __int_as_float(ri[0]);
        out[2 * blockIdx.x + 1] = -logf(t);
    }
}


#define WH_GV8_ENTRY(NAME, EPI, LN) extern "C" __global__ void __launch_bounds__(256) NAME(const float* x, \
    const signed char* w, const float* ws, const float* b, float* y, const int* ctl, const float* lw, const float* lb, \
    const char* pf, int K, int N, unsigned pfn) { wh_gv8<EPI, LN>(x, w, ws, b, y, ctl, lw, lb, K, N, pf, pfn); }
WH_GV8_ENTRY(wh_gemv8, 0, false)
WH_GV8_ENTRY(wh_gemv8_head, 4, false)
WH_GV8_ENTRY(wh_gemv8_res, 1, false)
WH_GV8_ENTRY(wh_gemv8_ln, 0, true)
WH_GV8_ENTRY(wh_gemv8_ln_gelu, 2, true)
WH_GV8_ENTRY(wh_gemv8_ln_bias, 3, true)

extern "C" __global__ void wh_bias_gelu(float* y, const float* b, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = wh_gelu(y[i] + b[i]);
}

// x += y + b
extern "C" __global__ void wh_resid_bias(float* x, const float* y, const float* b, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i] + b[i];
}

// Greedy choice on the card: the likeliest of the first n logits (the text tokens and the
// end token, every other id being masked) and its log-probability among them. The next step's
// token and position replace ctl[0] and ctl[1], and (token, log-prob) is appended to `out` at
// ctl[3], so steps recorded one after another need no host between them.
extern "C" __global__ void __launch_bounds__(1024) wh_pick(const float* logits, int* ctl, float* out,
    unsigned n, unsigned max_pos) {
    __shared__ float rv[32];
    __shared__ int ri[32];
    __shared__ float best_s;
    float bv = -3.0e38f; int bi = 0;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = (int)i; }
    }
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { rv[warp] = bv; ri[warp] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = rv[0]; int i = ri[0];
        for (unsigned w = 1; w < blockDim.x / 32; w++) if (rv[w] > v || (rv[w] == v && ri[w] < i)) { v = rv[w]; i = ri[w]; }
        rv[0] = v; ri[0] = i; best_s = v;
    }
    __syncthreads();
    float best = best_s, sum = 0.0f;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) sum += expf(logits[i] - best);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __syncthreads();
    if (lane == 0) rv[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (unsigned w = 0; w < blockDim.x / 32; w++) t += rv[w];
        int k = ctl[3];
        if (ctl[5]) return;
        // after the end token the steps that follow in a recorded block do no work and repeat it
        if (ctl[4]) { ri[0] = (int)n - 1; t = 1.0f; }
        else if (ri[0] == (int)n - 1) ctl[4] = 1;
        out[2 * k] = __int_as_float(ri[0]);
        out[2 * k + 1] = -logf(t);
        ctl[0] = ri[0];
        ctl[1] = min((unsigned)ctl[1] + 1u, max_pos);
        ctl[3] = k + 1;
    }
}

// ---------------------------------------------------------------------------------------
// wh_gemm_*: y[M,N] = x[M,K] . W[N,K]^T with f16 on both sides and f32 sums on m16n8k16
// tensor cores. A 128 x 128 tile per block over k steps of 32, three cp.async stages, 8 warps
// in a 4 x 2 grid of 32 x 64 (the fragment layout of gemm_mm_f16). K is a multiple of 8.
// What a column becomes on the way out is the entry's: a bias and the residual added in
// place, a bias and GELU as f16, the q/k/v split of a fused projection, an f16 copy, or a
// bias, GELU and the positions.
// ---------------------------------------------------------------------------------------
#define WG_SROW 40
#define WG_STAGE (2 * 128 * WG_SROW)
#define WG_RESID 0
#define WG_GELU_H 1
#define WG_QKV 2
#define WG_H 3
#define WG_POS 4
#define WG_F32 5
#define WG_KV 6

template <int EPI>
__device__ __forceinline__ void wh_gemm(const __half* x, const __half* w, void* o0, void* o1, void* o2,
    const float* bias, int K, int N, int M, int has_bias) {
    extern __shared__ __align__(16) __half wg_smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, R = lane >> 2, Q = lane & 3;
    const int nN = gridDim.x, nM = gridDim.y;
    const int lin = blockIdx.y * nN + blockIdx.x;
    const int per_group = 8 * nN;
    const int first_m = (lin / per_group) * 8;
    const int gsz = min(nM - first_m, 8);
    const int in_g = lin % per_group;
    const int m0 = (first_m + in_g % gsz) * 128;
    const int n0 = (in_g / gsz) * 128;
    const int wm = warp & 3, wn = warp >> 2;
    const int nk = (K + 31) / 32;

    float acc[2][8][4];
    #pragma unroll
    for (int a = 0; a < 2; a++)
        #pragma unroll
        for (int b = 0; b < 8; b++)
            #pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;

    auto load = [&](int st, int k0) {
        __half* sA = wg_smem + st * WG_STAGE;
        __half* sB = sA + 128 * WG_SROW;
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            int idx = tid + i * 256, r = idx >> 2, seg = idx & 3, k = k0 + seg * 8;
            int m = m0 + r, n = n0 + r;
            int ba = (m < M && k < K) ? 16 : 0, bb = (n < N && k < K) ? 16 : 0;
            const __half* sa = x + (ba ? (long long)m * K + k : 0);
            const __half* sb = w + (bb ? (long long)n * K + k : 0);
            unsigned da = (unsigned)__cvta_generic_to_shared(&sA[r * WG_SROW + seg * 8]);
            unsigned db = (unsigned)__cvta_generic_to_shared(&sB[r * WG_SROW + seg * 8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(da), "l"(sa), "r"(ba));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(db), "l"(sb), "r"(bb));
        }
    };
    load(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    if (nk > 1) load(1, 32);
    asm volatile("cp.async.commit_group;\n" ::);
    for (int kt = 0; kt < nk; kt++) {
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        if (kt + 2 < nk) load((kt + 2) % 3, (kt + 2) * 32);
        asm volatile("cp.async.commit_group;\n" ::);
        const __half* A = wg_smem + (kt % 3) * WG_STAGE;
        const __half* B = A + 128 * WG_SROW;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            unsigned a[2][4], b[8][2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const __half* ap = A + (wm * 32 + mi * 16 + (lane & 15)) * WG_SROW + ks + (lane >> 4) * 8;
                unsigned sa = (unsigned)__cvta_generic_to_shared(ap);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"(sa));
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ni += 2) {
                const __half* bp = B + (wn * 64 + ni * 8 + (lane >> 4) * 8 + (lane & 7)) * WG_SROW
                    + ks + ((lane >> 3) & 1) * 8;
                unsigned sb = (unsigned)__cvta_generic_to_shared(bp);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b[ni][0]), "=r"(b[ni][1]), "=r"(b[ni + 1][0]), "=r"(b[ni + 1][1]) : "r"(sb));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int ni = 0; ni < 8; ni++)
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[ni][0]), "r"(b[ni][1]));
        }
    }
    const int dq = N / 3;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            int m = m0 + wm * 32 + mi * 16 + hh * 8 + R;
            if (m >= M) continue;
            #pragma unroll
            for (int ni = 0; ni < 8; ni++) {
                int n = n0 + wn * 64 + ni * 8 + 2 * Q;
                if (n >= N) continue;
                float v0 = acc[mi][ni][hh * 2], v1 = acc[mi][ni][hh * 2 + 1];
                if (has_bias) { v0 += bias[n]; v1 += bias[n + 1]; }
                if (EPI == WG_RESID) {
                    float2* p = (float2*)((float*)o0 + (long long)m * N + n);
                    float2 o = *p; *p = make_float2(o.x + v0, o.y + v1);
                } else if (EPI == WG_GELU_H) {
                    *(__half2*)((__half*)o0 + (long long)m * N + n) = __floats2half2_rn(wh_gelu(v0), wh_gelu(v1));
                } else if (EPI == WG_H) {
                    *(__half2*)((__half*)o0 + (long long)m * N + n) = __floats2half2_rn(v0, v1);
                } else if (EPI == WG_POS) {
                    const float* pos = (const float*)o1;
                    *(float2*)((float*)o0 + (long long)m * N + n) = make_float2(
                        wh_gelu(v0) + pos[(long long)m * N + n], wh_gelu(v1) + pos[(long long)m * N + n + 1]);
                } else {
                    // fused q | k | v: q stays f32, k and v go to the f16 rows attention reads
                    if (n < dq) *(float2*)((float*)o0 + (long long)m * dq + n) = make_float2(v0, v1);
                    else if (n < 2 * dq) *(__half2*)((__half*)o1 + (long long)m * dq + n - dq) = __floats2half2_rn(v0, v1);
                    else *(__half2*)((__half*)o2 + (long long)m * dq + n - 2 * dq) = __floats2half2_rn(v0, v1);
                }
            }
        }
}

#define WG_ENTRY(NAME, EPI) extern "C" __global__ void __launch_bounds__(256) NAME(const __half* x, \
    const __half* w, void* o0, void* o1, void* o2, const float* bias, int K, int N, int M, int has_bias) { \
    wh_gemm<EPI>(x, w, o0, o1, o2, bias, K, N, M, has_bias); }
WG_ENTRY(wh_gemm_resid, WG_RESID)
WG_ENTRY(wh_gemm_gelu_h, WG_GELU_H)
WG_ENTRY(wh_gemm_qkv, WG_QKV)
WG_ENTRY(wh_gemm_h, WG_H)
WG_ENTRY(wh_gemm_pos, WG_POS)

// LayerNorm of f32 rows into f16 rows (the next matmul's input); one block per row. With
// has_add the row is first x + add, stored back into x.
extern "C" __global__ void __launch_bounds__(256) wh_ln_h(float* x, const float* add, const float* w, const float* b,
    __half* out, unsigned d, float eps, unsigned has_add) {
    __shared__ float part[256];
    __shared__ float part2[256];
    unsigned m = blockIdx.x, lid = threadIdx.x, ts = blockDim.x;
    float* xm = x + (unsigned long long)m * d;
    const float* am = add + (unsigned long long)m * d;
    float s = 0.0f;
    for (unsigned i = lid; i < d; i += ts) { if (has_add) xm[i] += am[i]; s += xm[i]; }
    part[lid] = s; __syncthreads();
    for (unsigned off = ts / 2u; off > 0u; off >>= 1u) { if (lid < off) part[lid] += part[lid + off]; __syncthreads(); }
    float mean = part[0] / (float)d;
    float s2 = 0.0f;
    for (unsigned i = lid; i < d; i += ts) { float v = xm[i] - mean; s2 += v * v; }
    part2[lid] = s2; __syncthreads();
    for (unsigned off = ts / 2u; off > 0u; off >>= 1u) { if (lid < off) part2[lid] += part2[lid + off]; __syncthreads(); }
    float inv = rsqrtf(part2[0] / (float)d + eps);
    for (unsigned i = lid; i < d; i += ts)
        out[(unsigned long long)m * d + i] = __float2half((xm[i] - mean) * inv * w[i] + b[i]);
}

// wh_mel_patch and wh_patch_s2 writing f16 rows (and reading f16 rows).
extern "C" __global__ void wh_mel_patch_h(const float* mel, const float* mx, __half* out,
    unsigned n_mel, unsigned have, unsigned total) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (unsigned long long)total * 3 * n_mel) return;
    unsigned t = (unsigned)(g / (3 * n_mel)), r = (unsigned)(g % (3 * n_mel));
    unsigned kk = r / n_mel, c = r % n_mel;
    long long s = (long long)t + kk - 1;
    float v = 0.0f;
    if (s >= 0 && s < total) {
        float x = (unsigned)s < have ? mel[(unsigned long long)s * n_mel + c] : -10.0f;
        v = (fmaxf(x, mx[0] - 8.0f) + 4.0f) / 4.0f;
    }
    out[g] = __float2half(v);
}

extern "C" __global__ void wh_patch_s2_h(const __half* h, __half* out, unsigned d, unsigned frames_in,
    unsigned rows_out) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (unsigned long long)rows_out * 3 * d) return;
    unsigned t = (unsigned)(g / (3 * d)), r = (unsigned)(g % (3 * d));
    unsigned kk = r / d, c = r % d;
    long long s = 2LL * t + kk - 1;
    out[g] = (s >= 0 && s < frames_in) ? h[(unsigned long long)s * d + c] : __float2half(0.0f);
}

// ---------------------------------------------------------------------------------------
// wh_gemm8_*: the same product over int8 rows and int8 weights with int32 sums on m16n8k32
// tensor cores. Rows carry one scale each (`xs`), weight rows one each (`ws`), applied to
// the sums before the epilogue. A k step is 64 bytes, the bytes of 32 halves, so the tile
// copies and fragment loads are those of wh_gemm. K is a multiple of 16.
// ---------------------------------------------------------------------------------------
template <int EPI, int BNT, int BM, int MI>
__device__ __forceinline__ void wh_gemm8(const signed char* x, const signed char* w, const float* xs,
    const float* ws, void* o0, void* o1, void* o2, const float* bias, int K, int N, int M, int lda, int ldw) {
    // tiles of BM rows by BNT columns, a warp 32 by BNT / 2; 96 rows make 1500 rows 16 tiles, so the
    // grids of the 1280-wide products come out at one wave of two blocks on each of the 82 multiprocessors
    constexpr int NWM = BM / (16 * MI), NT = NWM * 64, NI = BNT / 16, WNW = BNT / 2, STG = (BM + BNT) * 64;
    extern __shared__ __align__(16) __half wg_smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, R = lane >> 2, Q = lane & 3;
    const int nN = gridDim.x, nM = gridDim.y;
    const int lin = blockIdx.y * nN + blockIdx.x;
    const int per_group = 8 * nN;
    const int first_m = (lin / per_group) * 8;
    const int gsz = min(nM - first_m, 8);
    const int in_g = lin % per_group;
    const int m0 = (first_m + in_g % gsz) * BM;
    const int n0 = (in_g / gsz) * BNT;
    const int wm = warp % NWM, wn = warp / NWM;
    const int nk = (K + 63) / 64;

    int acc[MI][NI][4];
    #pragma unroll
    for (int a = 0; a < MI; a++)
        #pragma unroll
        for (int b = 0; b < NI; b++)
            #pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0;

    // each thread's 16-byte chunks of the A and B tiles: where they come from, where they go
    constexpr int SL = ((BM + BNT) * 4 + NT - 1) / NT;
    const signed char* gp[SL];
    unsigned so[SL];
    bool gok[SL];
    #pragma unroll
    for (int i = 0; i < SL; i++) {
        const int idx = tid + i * NT;
        const bool isb = idx >= BM * 4;
        const int cc = isb ? idx - BM * 4 : idx, r = cc >> 2, seg = cc & 3;
        const int rowg = (isb ? n0 : m0) + r;
        gok[i] = idx < (BM + BNT) * 4 && rowg < (isb ? N : M);
        gp[i] = (isb ? w : x) + (gok[i] ? (long long)rowg * (isb ? ldw : lda) + seg * 16 : 0);
        // 64-byte rows, the 16-byte chunks of a row permuted by the row pair: ldmatrix reads stay conflict free
        so[i] = (unsigned)__cvta_generic_to_shared(wg_smem) + (isb ? BM * 64 : 0) + r * 64 + ((seg ^ ((r >> 1) & 3)) * 16);
    }
    auto load = [&](int st, int k0) {
        #pragma unroll
        for (int i = 0; i < SL; i++)
            if (tid + i * NT < (BM + BNT) * 4)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(so[i] + st * STG), "l"(gp[i] + k0), "r"(gok[i] ? 16 : 0));
    };
    load(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    if (nk > 1) load(1, 64);
    asm volatile("cp.async.commit_group;\n" ::);
    for (int kt = 0; kt < nk; kt++) {
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        if (kt + 2 < nk) load((kt + 2) % 3, (kt + 2) * 64);
        asm volatile("cp.async.commit_group;\n" ::);
        const unsigned char* A = (const unsigned char*)wg_smem + (kt % 3) * STG;
        const unsigned char* B = A + BM * 64;
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            unsigned a[MI][4], b[NI][2];
            #pragma unroll
            for (int mi = 0; mi < MI; mi++) {
                const int row = wm * (16 * MI) + mi * 16 + (lane & 15), ch = ks * 2 + (lane >> 4);
                unsigned sa = (unsigned)__cvta_generic_to_shared(A + row * 64 + ((ch ^ ((row >> 1) & 3)) * 16));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"(sa));
            }
            #pragma unroll
            for (int ni = 0; ni < NI; ni += 2) {
                const int row = wn * WNW + ni * 8 + (lane >> 4) * 8 + (lane & 7), ch = ks * 2 + ((lane >> 3) & 1);
                unsigned sb = (unsigned)__cvta_generic_to_shared(B + row * 64 + ((ch ^ ((row >> 1) & 3)) * 16));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b[ni][0]), "=r"(b[ni][1]), "=r"(b[ni + 1][0]), "=r"(b[ni + 1][1]) : "r"(sb));
            }
            #pragma unroll
            for (int mi = 0; mi < MI; mi++)
                #pragma unroll
                for (int ni = 0; ni < NI; ni++)
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(acc[mi][ni][0]), "+r"(acc[mi][ni][1]), "+r"(acc[mi][ni][2]), "+r"(acc[mi][ni][3])
                        : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[ni][0]), "r"(b[ni][1]));
        }
    }
    const int dq = N / 3;
    #pragma unroll
    for (int mi = 0; mi < MI; mi++)
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            int m = m0 + wm * (16 * MI) + mi * 16 + hh * 8 + R;
            if (m >= M) continue;
            float sx = xs[m];
            #pragma unroll
            for (int ni = 0; ni < NI; ni++) {
                int n = n0 + wn * WNW + ni * 8 + 2 * Q;
                if (n >= N) continue;
                float v0 = (float)acc[mi][ni][hh * 2] * sx * ws[n] + bias[n];
                float v1 = (float)acc[mi][ni][hh * 2 + 1] * sx * ws[n + 1] + bias[n + 1];
                if (EPI == WG_RESID) {
                    float2* p = (float2*)((float*)o0 + (long long)m * N + n);
                    float2 o = *p; *p = make_float2(o.x + v0, o.y + v1);
                } else if (EPI == WG_GELU_H) {
                    *(__half2*)((__half*)o0 + (long long)m * N + n) = __floats2half2_rn(wh_gelu(v0), wh_gelu(v1));
                } else if (EPI == WG_KV) {
                    // two matrices side by side: the first half of the columns to o1, the rest to o2
                    const int hn = N / 2;
                    if (n < hn) *(__half2*)((__half*)o1 + (long long)m * hn + n) = __floats2half2_rn(v0, v1);
                    else *(__half2*)((__half*)o2 + (long long)m * hn + n - hn) = __floats2half2_rn(v0, v1);
                } else if (EPI == WG_F32) {
                    *(float2*)((float*)o0 + (long long)m * N + n) = make_float2(v0, v1);
                } else {
                    if (n < dq) *(float2*)((float*)o0 + (long long)m * dq + n) = make_float2(v0, v1);
                    else if (n < 2 * dq) *(__half2*)((__half*)o1 + (long long)m * dq + n - dq) = __floats2half2_rn(v0, v1);
                    else *(__half2*)((__half*)o2 + (long long)m * dq + n - 2 * dq) = __floats2half2_rn(v0, v1);
                }
            }
        }
}

#define WG8_ENTRY(NAME, EPI, BNT, BM, MI) extern "C" __global__ void __launch_bounds__(BM * 4 / MI, 2) NAME(const signed char* x, \
    const signed char* w, const float* xs, const float* ws, void* o0, void* o1, void* o2, const float* bias, \
    int K, int N, int M, int lda, int ldw) { wh_gemm8<EPI, BNT, BM, MI>(x, w, xs, ws, o0, o1, o2, bias, K, N, M, lda, ldw); }
WG8_ENTRY(wh_gemm8_f32, WG_F32, 128, 96, 2)
WG8_ENTRY(wh_gemm8_gelu_h, WG_GELU_H, 128, 128, 2)
WG8_ENTRY(wh_gemm8_qkv, WG_QKV, 128, 96, 2)
WG8_ENTRY(wh_gemm8_kv, WG_KV, 128, 128, 2)

__device__ __forceinline__ float wh_block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = red[0];
    for (unsigned i = 1; i < (blockDim.x >> 5); i++) r = fmaxf(r, red[i]);
    __syncthreads();
    return r;
}

// LayerNorm of f32 rows into int8 rows with a scale each (absmax / 127); one block per row.
// With has_add the row is first x + add, stored back into x.
extern "C" __global__ void __launch_bounds__(256) wh_ln_q(float* x, const float* add, const float* w, const float* b,
    signed char* out, float* scale, unsigned d, float eps, unsigned has_add) {
    __shared__ float part[256];
    __shared__ float part2[256];
    __shared__ float red[8];
    unsigned m = blockIdx.x, lid = threadIdx.x, ts = blockDim.x;
    float* xm = x + (unsigned long long)m * d;
    const float* am = add + (unsigned long long)m * d;
    float s = 0.0f;
    for (unsigned i = lid; i < d; i += ts) { if (has_add) xm[i] += am[i]; s += xm[i]; }
    part[lid] = s; __syncthreads();
    for (unsigned off = ts / 2u; off > 0u; off >>= 1u) { if (lid < off) part[lid] += part[lid + off]; __syncthreads(); }
    float mean = part[0] / (float)d;
    float s2 = 0.0f;
    for (unsigned i = lid; i < d; i += ts) { float v = xm[i] - mean; s2 += v * v; }
    part2[lid] = s2; __syncthreads();
    for (unsigned off = ts / 2u; off > 0u; off >>= 1u) { if (lid < off) part2[lid] += part2[lid + off]; __syncthreads(); }
    float inv = rsqrtf(part2[0] / (float)d + eps);
    float mx = 0.0f;
    for (unsigned i = lid; i < d; i += ts) mx = fmaxf(mx, fabsf((xm[i] - mean) * inv * w[i] + b[i]));
    mx = wh_block_max(mx, red);
    float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
    for (unsigned i = lid; i < d; i += ts)
        out[(unsigned long long)m * d + i] = (signed char)__float2int_rn(((xm[i] - mean) * inv * w[i] + b[i]) / sc);
    if (lid == 0) scale[m] = sc;
}

// The rows below are one warp each, held in registers: no block barriers, one read of the row.
// wh_ln_qw: wh_ln_q for rows of at most 1280. 8 rows a block.
extern "C" __global__ void __launch_bounds__(256) wh_ln_qw(float* x, const float* add, const float* w, const float* b,
    signed char* out, float* scale, unsigned d, float eps, unsigned has_add, unsigned rows) {
    const unsigned m = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= rows) return;
    float4* xm = (float4*)(x + (unsigned long long)m * d);
    const float4* am = (const float4*)(add + (unsigned long long)m * d);
    const unsigned d4 = d >> 2;
    float4 v[10];
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 10; j++) {
        const unsigned c = lane + 32 * j;
        if (c < d4) {
            float4 t = xm[c];
            if (has_add) { float4 a = am[c]; t.x += a.x; t.y += a.y; t.z += a.z; t.w += a.w; xm[c] = t; }
            v[j] = t;
            s += t.x + t.y + t.z + t.w;
        }
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / (float)d;
    float s2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 10; j++) {
        if (lane + 32 * j < d4) {
            float a = v[j].x - mean, bb = v[j].y - mean, c2 = v[j].z - mean, e = v[j].w - mean;
            s2 += a * a + bb * bb + c2 * c2 + e * e;
        }
    }
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    const float inv = rsqrtf(s2 / (float)d + eps);
    float mx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 10; j++) {
        const unsigned c = lane + 32 * j;
        if (c < d4) {
            float4 wv = ((const float4*)w)[c], bv = ((const float4*)b)[c];
            v[j].x = (v[j].x - mean) * inv * wv.x + bv.x; v[j].y = (v[j].y - mean) * inv * wv.y + bv.y;
            v[j].z = (v[j].z - mean) * inv * wv.z + bv.z; v[j].w = (v[j].w - mean) * inv * wv.w + bv.w;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
        }
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
    char4* op = (char4*)(out + (unsigned long long)m * d);
    #pragma unroll
    for (int j = 0; j < 10; j++) {
        const unsigned c = lane + 32 * j;
        if (c < d4) {
            char4 q;
            q.x = (signed char)__float2int_rn(v[j].x / sc); q.y = (signed char)__float2int_rn(v[j].y / sc);
            q.z = (signed char)__float2int_rn(v[j].z / sc); q.w = (signed char)__float2int_rn(v[j].w / sc);
            op[c] = q;
        }
    }
    if (lane == 0) scale[m] = sc;
}

// wh_quant_f for rows of at most 1280 (n a multiple of 4), a warp a row.
extern "C" __global__ void __launch_bounds__(256) wh_quant_fw(const float* x, signed char* out, float* scale, unsigned n, unsigned rows) {
    const unsigned m = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= rows) return;
    const float4* xm = (const float4*)(x + (unsigned long long)m * n);
    const unsigned n4 = n >> 2;
    float4 v[10];
    float mx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 10; j++) {
        const unsigned c = lane + 32 * j;
        if (c < n4) { v[j] = xm[c]; mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w)))); }
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
    char4* op = (char4*)(out + (unsigned long long)m * n);
    #pragma unroll
    for (int j = 0; j < 10; j++) {
        const unsigned c = lane + 32 * j;
        if (c < n4) {
            char4 q;
            q.x = (signed char)__float2int_rn(v[j].x / sc); q.y = (signed char)__float2int_rn(v[j].y / sc);
            q.z = (signed char)__float2int_rn(v[j].z / sc); q.w = (signed char)__float2int_rn(v[j].w / sc);
            op[c] = q;
        }
    }
    if (lane == 0) scale[m] = sc;
}

// wh_quant_h for rows of at most 5120 halves (n a multiple of 8), a warp a row.
extern "C" __global__ void __launch_bounds__(256) wh_quant_hw(const __half* x, signed char* out, float* scale, unsigned n, unsigned rows) {
    const unsigned m = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= rows) return;
    const uint4* xm = (const uint4*)(x + (unsigned long long)m * n);
    const unsigned n8 = n >> 3;
    uint4 v[20];
    float mx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 20; j++) {
        const unsigned c = lane + 32 * j;
        if (c < n8) {
            v[j] = xm[c];
            const __half2* hp = (const __half2*)&v[j];
            #pragma unroll
            for (int i = 0; i < 4; i++) { float2 f = __half22float2(hp[i]); mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y))); }
        }
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
    uint2* op = (uint2*)(out + (unsigned long long)m * n);
    #pragma unroll
    for (int j = 0; j < 20; j++) {
        const unsigned c = lane + 32 * j;
        if (c < n8) {
            const __half2* hp = (const __half2*)&v[j];
            signed char q[8];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float2 f = __half22float2(hp[i]);
                q[2 * i] = (signed char)__float2int_rn(f.x / sc); q[2 * i + 1] = (signed char)__float2int_rn(f.y / sc);
            }
            op[c] = *(uint2*)q;
        }
    }
    if (lane == 0) scale[m] = sc;
}

// Rows [lo, hi) of every slab (blocks of `slab` rows of `row` halves, `row` a multiple of 8)
// copied from src to dst: blockIdx.y picks the slab.
extern "C" __global__ void __launch_bounds__(256) wh_restore(__half* dst, const __half* src, unsigned slab,
    unsigned row, unsigned lo, unsigned hi) {
    unsigned long long n = (unsigned long long)(hi - lo) * row / 8;
    unsigned long long base = ((unsigned long long)blockIdx.y * slab + lo) * row;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (unsigned long long)gridDim.x * blockDim.x)
        ((uint4*)(dst + base))[i] = ((const uint4*)(src + base))[i];
}

// Rows of f32 into int8 with a scale each.
extern "C" __global__ void __launch_bounds__(256) wh_quant_f(const float* x, signed char* out, float* scale, unsigned n) {
    __shared__ float red[8];
    const float* xm = x + (unsigned long long)blockIdx.x * n;
    float mx = 0.0f;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, fabsf(xm[i]));
    mx = wh_block_max(mx, red);
    float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x)
        out[(unsigned long long)blockIdx.x * n + i] = (signed char)__float2int_rn(xm[i] / sc);
    if (threadIdx.x == 0) scale[blockIdx.x] = sc;
}

// Rows of f16 into int8 with a scale each.
extern "C" __global__ void __launch_bounds__(256) wh_quant_h(const __half* x, signed char* out, float* scale, unsigned n) {
    __shared__ float red[8];
    const __half* xm = x + (unsigned long long)blockIdx.x * n;
    float mx = 0.0f;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, fabsf(__half2float(xm[i])));
    mx = wh_block_max(mx, red);
    float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x)
        out[(unsigned long long)blockIdx.x * n + i] = (signed char)__float2int_rn(__half2float(xm[i]) / sc);
    if (threadIdx.x == 0) scale[blockIdx.x] = sc;
}
"#;
