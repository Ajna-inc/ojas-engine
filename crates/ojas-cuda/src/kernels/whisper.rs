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
//! | wh_bias_gelu       | y, b                                                 | n                               |
//! | wh_resid_bias      | x, y, b                                              | n                               |

pub const NAMES: &[&str] = &[
    "wh_mel_frames", "wh_mel_max", "wh_mel_patch", "wh_patch_s2", "wh_add_pos", "wh_embed",
    "wh_qkv_put", "wh_attn1", "wh_bias_gelu", "wh_resid_bias",
];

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

// ctl = [token, position, encoded frames]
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
// when fixed is 0, or the window's encoded frames when fixed is 1.
extern "C" __global__ void __launch_bounds__(256) wh_attn1(const float* q, const __half* K, const __half* V,
    float* out, const int* ctl, unsigned hd, unsigned d, unsigned fixed, float scale) {
    __shared__ float sc[1536];
    __shared__ float red[8];
    __shared__ float part[4][64];
    unsigned len = fixed > 1 ? fixed : (fixed == 1 ? (unsigned)ctl[2] : (unsigned)ctl[1] + 1);
    unsigned h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* qh = q + (unsigned long long)h * hd;
    for (unsigned u = warp; u < len; u += 8) {
        const __half* k = K + (unsigned long long)u * d + (unsigned long long)h * hd;
        float s = 0.0f;
        for (unsigned i = lane; i < hd; i += 32) s += qh[i] * __half2float(k[i]);
        s = warp_sum(s);
        if (lane == 0) sc[u] = s * scale;
    }
    __syncthreads();
    float mx = -3.0e38f;
    for (unsigned u = threadIdx.x; u < len; u += 256) mx = fmaxf(mx, sc[u]);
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
    // 4 groups of 64 threads: each takes every fourth key for one output dim
    unsigned grp = threadIdx.x >> 6, dim = threadIdx.x & 63;
    float acc = 0.0f;
    if (dim < hd) {
        for (unsigned u = grp; u < len; u += 4)
            acc += sc[u] * __half2float(V[(unsigned long long)u * d + (unsigned long long)h * hd + dim]);
    }
    part[grp][dim] = acc;
    __syncthreads();
    if (grp == 0 && dim < hd)
        out[(unsigned long long)h * hd + dim] = (part[0][dim] + part[1][dim] + part[2][dim] + part[3][dim]) / den;
}

__device__ __forceinline__ float wh_gelu(float g) {
    float inner = 0.7978845608f * (g + 0.044715f * g * g * g);
    inner = fminf(fmaxf(inner, -30.0f), 30.0f);
    return 0.5f * g * (1.0f + tanhf(inner));
}

extern "C" __global__ void wh_bias_gelu(float* y, const float* b, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = wh_gelu(y[i] + b[i]);
}

// x += y + b
extern "C" __global__ void wh_resid_bias(float* x, const float* y, const float* b, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i] + b[i];
}
"#;
