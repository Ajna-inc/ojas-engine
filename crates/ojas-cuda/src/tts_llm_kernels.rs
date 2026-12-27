//! Kernels of the audio-token language model runner (`crate::tts_llm`): a Llama-architecture
//! decoder at batch one (and a few tokens at once for the prompt), working on the rounding points
//! of the model's own bfloat16 arithmetic so its choices agree with the reference's.
//!
//! The residual stream and every activation are f32 numbers holding bfloat16 values. Weights are
//! bfloat16 or int8 with a scale per 128 inputs. The per-step values (position, token, seen
//! flags) live in device memory so a recorded graph can replay the whole step.

pub const SRC: &str = r#"
typedef unsigned short bf16;
__device__ __forceinline__ float b2f(unsigned short h) { return __uint_as_float(((unsigned)h) << 16); }
__device__ __forceinline__ float bfr(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}
__device__ __forceinline__ unsigned short f2b(float x) { return (unsigned short)(__float_as_uint(bfr(x)) >> 16); }

struct St { int pos; int token; int step; int seed; };

// ---- weight readers: eight inputs of one row per call -------------------------------------------
struct WB {   // bfloat16, 16 bytes = 8 values per lane step
    __device__ __forceinline__ static void load(const void* W, const float* S, long long row, int K, int i, uint4& raw, float& sc) {
        raw = __ldg(((const uint4*)((const unsigned short*)W + row * K)) + i);
        sc = 1.f;
    }
    __device__ __forceinline__ static void unpack(const uint4& r, float sc, float* o) {
        o[0] = __uint_as_float(r.x << 16); o[1] = __uint_as_float(r.x & 0xffff0000u);
        o[2] = __uint_as_float(r.y << 16); o[3] = __uint_as_float(r.y & 0xffff0000u);
        o[4] = __uint_as_float(r.z << 16); o[5] = __uint_as_float(r.z & 0xffff0000u);
        o[6] = __uint_as_float(r.w << 16); o[7] = __uint_as_float(r.w & 0xffff0000u);
    }
    // the dot product of the eight weights with eight bfloat16 inputs (as raw halves)
    __device__ __forceinline__ static float dot(const uint4& r, float sc, const unsigned short* xp) {
        uint4 x = *(const uint4*)xp;
        float s0 = __uint_as_float(r.x << 16) * __uint_as_float(x.x << 16);
        float s1 = __uint_as_float(r.x & 0xffff0000u) * __uint_as_float(x.x & 0xffff0000u);
        float s2 = __uint_as_float(r.y << 16) * __uint_as_float(x.y << 16);
        float s3 = __uint_as_float(r.y & 0xffff0000u) * __uint_as_float(x.y & 0xffff0000u);
        s0 = fmaf(__uint_as_float(r.z << 16), __uint_as_float(x.z << 16), s0);
        s1 = fmaf(__uint_as_float(r.z & 0xffff0000u), __uint_as_float(x.z & 0xffff0000u), s1);
        s2 = fmaf(__uint_as_float(r.w << 16), __uint_as_float(x.w << 16), s2);
        s3 = fmaf(__uint_as_float(r.w & 0xffff0000u), __uint_as_float(x.w & 0xffff0000u), s3);
        return (s0 + s1) + (s2 + s3);
    }
    static const int PER = 8;
};
struct W8 {   // int8 with a f32 scale per 128 inputs, 16 bytes = 16 values per lane step
    __device__ __forceinline__ static void load(const void* W, const float* S, long long row, int K, int i, uint4& raw, float& sc) {
        raw = __ldg(((const uint4*)((const signed char*)W + row * K)) + i);
        sc = __ldg(S + row * (K >> 7) + (i >> 3));
    }
    __device__ __forceinline__ static void unpack(const uint4& r, float sc, float* o) {
        unsigned w[4] = {r.x, r.y, r.z, r.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            o[4*j+0] = (float)(signed char)(w[j] & 0xff) * sc;
            o[4*j+1] = (float)(signed char)((w[j] >> 8) & 0xff) * sc;
            o[4*j+2] = (float)(signed char)((w[j] >> 16) & 0xff) * sc;
            o[4*j+3] = (float)(signed char)(w[j] >> 24) * sc;
        }
    }
    __device__ __forceinline__ static float dot(const uint4& r, float sc, const unsigned short* xp) {
        uint4 xa = *(const uint4*)xp, xb = *((const uint4*)xp + 1);
        unsigned xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        unsigned w[4] = {r.x, r.y, r.z, r.w};
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            s0 = fmaf((float)(signed char)(w[j] & 0xff), __uint_as_float(xw[2*j] << 16), s0);
            s1 = fmaf((float)(signed char)((w[j] >> 8) & 0xff), __uint_as_float(xw[2*j] & 0xffff0000u), s1);
            s2 = fmaf((float)(signed char)((w[j] >> 16) & 0xff), __uint_as_float(xw[2*j+1] << 16), s2);
            s3 = fmaf((float)(signed char)(w[j] >> 24), __uint_as_float(xw[2*j+1] & 0xffff0000u), s3);
        }
        return ((s0 + s1) + (s2 + s3)) * sc;
    }
    static const int PER = 16;
};

// EPI 0: y = round(acc)         1: res += round(acc)  (rounded)       2: y = silu(gate) * up
template <class WT, int NB, int EPI>
__device__ void gemv_t(const void* W, const float* S, const void* W2, const float* S2, const float* x, const float* nw,
                       float* y, float* res, int K, int N, float eps, int rnd, int norm) {
    __shared__ float red[8][NB];
    __shared__ float rinv[NB];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (norm) {
        float ss[NB];
        #pragma unroll
        for (int b = 0; b < NB; b++) ss[b] = 0.f;
        for (int k = threadIdx.x; k < K; k += 256) {
            #pragma unroll
            for (int b = 0; b < NB; b++) { float v = x[(long long)b * K + k]; ss[b] += v * v; }
        }
        #pragma unroll
        for (int b = 0; b < NB; b++) {
            float v = ss[b];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) red[warp][b] = v;
        }
        __syncthreads();
        if (threadIdx.x < NB) {
            float t = 0.f;
            for (int w = 0; w < 8; w++) t += red[w][threadIdx.x];
            rinv[threadIdx.x] = rsqrtf(t / (float)K + eps);
        }
        __syncthreads();
    }
    long long n = (long long)blockIdx.x * 8 + warp;
    if (n >= N) return;
    float acc[NB], acc2[NB];
    #pragma unroll
    for (int b = 0; b < NB; b++) { acc[b] = 0.f; acc2[b] = 0.f; }
    const int PER = WT::PER;
    int nv = K / PER;
    for (int i0 = 0; i0 < nv; i0 += 32 * 2) {
        uint4 r[2], r2[2];
        float sc[2], sc2[2];
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            int i = i0 + u * 32 + lane;
            WT::load(W, S, n, K, i, r[u], sc[u]);
            if (EPI == 2) WT::load(W2, S2, n, K, i, r2[u], sc2[u]);
        }
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            int i = i0 + u * 32 + lane;
            float w[PER], w2[PER];
            WT::unpack(r[u], sc[u], w);
            if (EPI == 2) WT::unpack(r2[u], sc2[u], w2);
            #pragma unroll
            for (int b = 0; b < NB; b++) {
                const float4* xp = (const float4*)(x + (long long)b * K + (long long)i * PER);
                float xv[PER];
                #pragma unroll
                for (int q = 0; q < PER / 4; q++) { float4 t = xp[q]; xv[4*q] = t.x; xv[4*q+1] = t.y; xv[4*q+2] = t.z; xv[4*q+3] = t.w; }
                if (norm) {
                    const float4* np = (const float4*)(nw + (long long)i * PER);
                    #pragma unroll
                    for (int q = 0; q < PER / 4; q++) {
                        float4 t = np[q];
                        xv[4*q] = bfr(bfr(xv[4*q] * rinv[b]) * t.x); xv[4*q+1] = bfr(bfr(xv[4*q+1] * rinv[b]) * t.y);
                        xv[4*q+2] = bfr(bfr(xv[4*q+2] * rinv[b]) * t.z); xv[4*q+3] = bfr(bfr(xv[4*q+3] * rinv[b]) * t.w);
                    }
                }
                float a = acc[b], a2 = acc2[b];
                #pragma unroll
                for (int j = 0; j < PER; j++) { a = fmaf(w[j], xv[j], a); if (EPI == 2) a2 = fmaf(w2[j], xv[j], a2); }
                acc[b] = a; acc2[b] = a2;
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < NB; b++) {
        float v = acc[b], v2 = acc2[b];
        for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, o); if (EPI == 2) v2 += __shfl_xor_sync(0xffffffffu, v2, o); }
        if (lane == 0) {
            long long o = (long long)b * N + n;
            if (EPI == 0) y[o] = rnd ? bfr(v) : v;
            else if (EPI == 1) res[o] = bfr(res[o] + bfr(v));
            else {
                float g = bfr(v), u = bfr(v2);
                float sg = bfr(g / (1.f + expf(-g)));
                y[o] = bfr(sg * u);
            }
        }
    }
}


// One token (decode): the input is staged once per block in shared memory as bfloat16 (normalised there
// when `norm`), the first weights are requested before that so the reads overlap it. One warp per row.
template <class WT, int EPI>
__device__ __forceinline__ void gemv1_t(const void* W, const float* S, const void* W2, const float* S2, const float* x, const float* nw,
                                        float* y, float* res, int K, int N, float eps, int rnd, int norm) {
    extern __shared__ __align__(16) unsigned short xs[];
    __shared__ float red[8];
    __shared__ float rinv_s;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    long long n = (long long)blockIdx.x * 8 + warp;
    const int PER = WT::PER;
    const int nv = K / PER;
    constexpr int U = 4;
    uint4 r[U], r2[U];
    float sc[U], sc2[U];
    bool act = n < N;
    if (act) {
        #pragma unroll
        for (int u = 0; u < U; u++) {
            int i = u * 32 + lane;
            if (i < nv) { WT::load(W, S, n, K, i, r[u], sc[u]); if (EPI == 2) WT::load(W2, S2, n, K, i, r2[u], sc2[u]); }
        }
    }
    float ss = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) {
        float v = x[k];
        ss += v * v;
        xs[k] = (unsigned short)(__float_as_uint(v) >> 16);
    }
    if (norm) {
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        if (threadIdx.x == 0) {
            float t = 0.f;
            for (int w = 0; w < 8; w++) t += red[w];
            rinv_s = rsqrtf(t / (float)K + eps);
        }
        __syncthreads();
        float ri = rinv_s;
        for (int k = threadIdx.x; k < K; k += 256) xs[k] = f2b(bfr(b2f(xs[k]) * ri) * nw[k]);
    }
    __syncthreads();
    if (!act) return;
    float acc = 0.f, acc2 = 0.f;
    for (int i0 = 0; i0 < nv; i0 += 32 * U) {
        if (i0 > 0) {
            #pragma unroll
            for (int u = 0; u < U; u++) {
                int i = i0 + u * 32 + lane;
                if (i < nv) { WT::load(W, S, n, K, i, r[u], sc[u]); if (EPI == 2) WT::load(W2, S2, n, K, i, r2[u], sc2[u]); }
            }
        }
        #pragma unroll
        for (int u = 0; u < U; u++) {
            int i = i0 + u * 32 + lane;
            if (i < nv) {
                acc += WT::dot(r[u], sc[u], xs + (long long)i * PER);
                if (EPI == 2) acc2 += WT::dot(r2[u], sc2[u], xs + (long long)i * PER);
            }
        }
    }
    float v = acc, v2 = acc2;
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, o); if (EPI == 2) v2 += __shfl_xor_sync(0xffffffffu, v2, o); }
    if (lane == 0) {
        if (EPI == 0) y[n] = rnd ? bfr(v) : v;
        else if (EPI == 1) res[n] = bfr(res[n] + bfr(v));
        else {
            float g = bfr(v), u = bfr(v2);
            float sg = bfr(g / (1.f + expf(-g)));
            y[n] = bfr(sg * u);
        }
    }
}

#define GEMV1(NAME, WT, EPI) \
extern "C" __global__ void __launch_bounds__(256) NAME(const void* W, const float* S, const void* W2, const float* S2, \
    const float* x, const float* nw, float* y, float* res, int K, int N, float eps, int rnd, int norm) { \
    gemv1_t<WT, EPI>(W, S, W2, S2, x, nw, y, res, K, N, eps, rnd, norm); }
GEMV1(llm_gemv1_bf_0, WB, 0)
GEMV1(llm_gemv1_bf_1, WB, 1)
GEMV1(llm_gemv1_bf_2, WB, 2)
GEMV1(llm_gemv1_i8_0, W8, 0)
GEMV1(llm_gemv1_i8_1, W8, 1)
GEMV1(llm_gemv1_i8_2, W8, 2)

// y[t] = bfloat16-rounded rmsnorm of x[t] times the weight, for the prompt chunk. grid (tokens).
extern "C" __global__ void __launch_bounds__(256) llm_rmsnorm(const float* x, const float* nw, float* y, int K, float eps) {
    __shared__ float red[8];
    __shared__ float rinv;
    const float* xr = x + (long long)blockIdx.x * K;
    float ss = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) { float v = xr[k]; ss += v * v; }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int w = 0; w < 8; w++) t += red[w]; rinv = rsqrtf(t / (float)K + eps); }
    __syncthreads();
    for (int k = threadIdx.x; k < K; k += 256) y[(long long)blockIdx.x * K + k] = bfr(bfr(xr[k] * rinv) * nw[k]);
}

#define GEMV(NAME, WT, NB, EPI) \
extern "C" __global__ void __launch_bounds__(256) NAME(const void* W, const float* S, const void* W2, const float* S2, \
    const float* x, const float* nw, float* y, float* res, int K, int N, float eps, int rnd, int norm) { \
    gemv_t<WT, NB, EPI>(W, S, W2, S2, x, nw, y, res, K, N, eps, rnd, norm); }
GEMV(llm_gemv_bf_1, WB, 1, 0)
GEMV(llm_gemv_bf_1r, WB, 1, 1)
GEMV(llm_gemv_bf_1g, WB, 1, 2)
GEMV(llm_gemv_bf_8, WB, 8, 0)
GEMV(llm_gemv_bf_8r, WB, 8, 1)
GEMV(llm_gemv_bf_8g, WB, 8, 2)
GEMV(llm_gemv_i8_1, W8, 1, 0)
GEMV(llm_gemv_i8_1r, W8, 1, 1)
GEMV(llm_gemv_i8_1g, W8, 1, 2)
GEMV(llm_gemv_i8_8, W8, 8, 0)
GEMV(llm_gemv_i8_8r, W8, 8, 1)
GEMV(llm_gemv_i8_8g, W8, 8, 2)

// h[t][:] = table[ids[t]][:]  (ids from the device for the decode step, from `tok` for a prompt chunk)
extern "C" __global__ void llm_embed(const unsigned short* __restrict__ table, const int* __restrict__ ids, const St* st,
                                     float* h, int D, int from_state, int lo) {
    int t = blockIdx.y;
    int id = from_state ? st->token - lo : ids[t];
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D; d += gridDim.x * blockDim.x)
        h[(long long)t * D + d] = b2f(table[(long long)id * D + d]);
}

// RoPE on the query and key heads of qkv [t][(NH + 2 KV) * HD] with HD/2 rotation pairs and
// the cache write. Position of token t is st->pos + t. Cache layout: [kv head][max][HD] bf16.
extern "C" __global__ void llm_rope_kv(float* qkv, unsigned short* kc, unsigned short* vc, const St* st, const float* inv_freq,
                                       int NH, int KV, int HD, int maxlen) {
    int t = blockIdx.y;
    int pos = st->pos + t;
    int heads = NH + 2 * KV;
    int half = HD / 2;
    int per = heads * half;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < per; e += gridDim.x * blockDim.x) {
        int h = e / half, i = e % half;
        float* p = qkv + (long long)t * heads * HD + h * HD;
        if (h >= NH + KV) {
            int kh = h - NH - KV;
            vc[((long long)kh * maxlen + pos) * HD + i] = f2b(p[i]);
            vc[((long long)kh * maxlen + pos) * HD + i + half] = f2b(p[i + half]);
            continue;
        }
        float ang = (float)pos * inv_freq[i];
        float c = bfr(cosf(ang)), s = bfr(sinf(ang));
        float a = p[i], b = p[i + half];
        float oa = bfr(bfr(a * c) + bfr(-b * s));
        float ob = bfr(bfr(b * c) + bfr(a * s));
        p[i] = oa; p[i + half] = ob;
        if (h >= NH) {
            int kh = h - NH;
            kc[((long long)kh * maxlen + pos) * HD + i] = f2b(oa);
            kc[((long long)kh * maxlen + pos) * HD + i + half] = f2b(ob);
        }
    }
}

// Attention of one query head over the cached keys 0..=pos (causal for chunk token t). HD = 128.
// grid (NH, tokens), 256 threads. out [t][NH * HD].
extern "C" __global__ void __launch_bounds__(256) llm_attn(const float* __restrict__ qkv, const unsigned short* __restrict__ kc,
                                                          const unsigned short* __restrict__ vc, const St* st, float* out,
                                                          int NH, int KV, int maxlen, float scale) {
    extern __shared__ float sm[];            // scores [len] then partial sums
    int h = blockIdx.x, t = blockIdx.y;
    int len = st->pos + t + 1;
    int kh = h / (NH / KV);
    int heads = NH + 2 * KV;
    const float* q = qkv + (long long)t * heads * 128 + h * 128;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float qv[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) qv[j] = q[lane * 4 + j];
    const unsigned short* kb = kc + (long long)kh * maxlen * 128;
    const unsigned short* vb = vc + (long long)kh * maxlen * 128;
    for (int j = warp; j < len; j += 8) {
        uint2 r = *((const uint2*)(kb + (long long)j * 128) + lane);
        float s = qv[0] * __uint_as_float(r.x << 16) + qv[1] * __uint_as_float(r.x & 0xffff0000u)
                + qv[2] * __uint_as_float(r.y << 16) + qv[3] * __uint_as_float(r.y & 0xffff0000u);
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) sm[j] = s * scale;
    }
    __syncthreads();
    __shared__ float red[8];
    float m = -3.4e38f;
    for (int j = threadIdx.x; j < len; j += 256) m = fmaxf(m, sm[j]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < 8; w++) m = fmaxf(m, red[w]);
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < len; j += 256) { float e = expf(sm[j] - m); sm[j] = e; sum += e; }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    sum = 0.f;
    for (int w = 0; w < 8; w++) sum += red[w];
    __syncthreads();
    // PV: thread (d = tid & 127) takes positions of parity tid >> 7
    int d = threadIdx.x & 127, half = threadIdx.x >> 7;
    float acc = 0.f;
    for (int j = half; j < len; j += 2) acc += sm[j] * b2f(vb[(long long)j * 128 + d]);
    float* part = sm + len;
    __syncthreads();
    if (half == 1) part[d] = acc;
    __syncthreads();
    if (half == 0) out[(long long)t * NH * 128 + h * 128 + d] = bfr((acc + part[d]) / sum);
}

__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

// First stage of the choice: penalise seen tokens, then each block keeps its 8 best (value, token)
// pairs. logits [rows] are for token ids lo .. lo + rows. 128 blocks of 256 threads.
extern "C" __global__ void __launch_bounds__(256) llm_pick1(const float* logits, const unsigned char* seen, float* cv, int* ci,
                                                           int rows, int lo, float rep) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    __shared__ float rv[8];
    __shared__ int ri[8];
    __shared__ int ra[8];
    float bv[4]; int bi[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) { bv[j] = -3.4e38f; bi[j] = 0x7fffffff; }
    for (int r = blockIdx.x * 256 + threadIdx.x; r < rows; r += 128 * 256) {
        float v = logits[r];
        int id = lo + r;
        if (seen[id]) v = v > 0.f ? v / rep : v * rep;
        // insert (v, id) into the sorted local list
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (better(v, id, bv[j], bi[j])) { float tv = bv[j]; int ti = bi[j]; bv[j] = v; bi[j] = id; v = tv; id = ti; }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) { sv[threadIdx.x * 4 + j] = bv[j]; si[threadIdx.x * 4 + j] = bi[j]; }
    __syncthreads();
    for (int round = 0; round < 8; round++) {
        float v = -3.4e38f; int id = 0x7fffffff, at = -1;
        for (int e = threadIdx.x; e < 1024; e += 256)
            if (better(sv[e], si[e], v, id)) { v = sv[e]; id = si[e]; at = e; }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, o); int oi = __shfl_xor_sync(0xffffffffu, id, o); int oa = __shfl_xor_sync(0xffffffffu, at, o);
            if (better(ov, oi, v, id)) { v = ov; id = oi; at = oa; }
        }
        if ((threadIdx.x & 31) == 0) { rv[threadIdx.x >> 5] = v; ri[threadIdx.x >> 5] = id; ra[threadIdx.x >> 5] = at; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bvv = rv[0]; int bii = ri[0]; int baa = ra[0];
            for (int w = 1; w < 8; w++) if (better(rv[w], ri[w], bvv, bii)) { bvv = rv[w]; bii = ri[w]; baa = ra[w]; }
            cv[blockIdx.x * 8 + round] = bvv; ci[blockIdx.x * 8 + round] = bii;
            // remove it
            if (baa >= 0) { sv[baa] = -3.4e38f; si[baa] = 0x7fffffff; }
        }
        __syncthreads();
    }
}

// Second stage: sort the 1024 candidates, then greedy choice (temp <= 0) or temperature, top-p and a
// random draw. Writes the token to the state, marks it seen, and advances the step and position.
extern "C" __global__ void __launch_bounds__(1024) llm_pick2(const float* cv, const int* ci, St* st, unsigned char* seen,
                                                            int* out_tokens, float temp, float top_p, int advance) {
    __shared__ float v[1024];
    __shared__ int id[1024];
    __shared__ float pr[1024];
    __shared__ int pick_s;
    int t = threadIdx.x;
    v[t] = cv[t]; id[t] = ci[t];
    __syncthreads();
    for (int k = 2; k <= 1024; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ix = t ^ j;
            if (ix > t) {
                bool up = (t & k) == 0;   // want descending in `better` order when up
                bool sw = up ? better(v[ix], id[ix], v[t], id[t]) : better(v[t], id[t], v[ix], id[ix]);
                if (sw) { float tv = v[t]; v[t] = v[ix]; v[ix] = tv; int ti = id[t]; id[t] = id[ix]; id[ix] = ti; }
            }
            __syncthreads();
        }
    // every thread takes its own candidate through the same arithmetic: the weights, their running
    // sums (a block scan) and the nucleus end, so the choice is made in parallel
    __shared__ float wsum[32];
    __shared__ int lastj;
    __shared__ float tot, incl_last;
    __shared__ float u_s;
    int lane = t & 31, wp = t >> 5;
    if (temp > 0.f) {
        float m = v[0];
        float e = (v[t] > -1e38f) ? expf((v[t] - m) / temp) : 0.f;
        pr[t] = e;
        float x = e;
        for (int o = 1; o < 32; o <<= 1) { float y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) wsum[wp] = x;
        __syncthreads();
        if (wp == 0) {
            float w = wsum[lane];
            for (int o = 1; o < 32; o <<= 1) { float y = __shfl_up_sync(0xffffffffu, w, o); if (lane >= o) w += y; }
            wsum[lane] = w;
        }
        __syncthreads();
        float incl = x + (wp > 0 ? wsum[wp - 1] : 0.f);
        if (t == 1023) { tot = incl; lastj = 1023; }
        if (t == 0) {
            unsigned long long z = ((unsigned long long)(unsigned)st->seed << 32) + (unsigned)st->step + 0x9E3779B97F4A7C15ull;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
            u_s = ((float)(z >> 40) + 0.5f) * (1.0f / 16777216.0f);
        }
        __syncthreads();
        // the nucleus ends before the first j > 0 whose preceding mass already reaches top_p
        float excl = incl - e;
        if (t > 0 && excl / tot >= top_p) atomicMin(&lastj, t - 1);
        __syncthreads();
        pr[t] = incl;   // pr now holds the running sums
        __syncthreads();
        int last = lastj;
        float r = u_s * pr[last];
        // the first j <= last whose running sum reaches r (candidates are in descending order)
        if (t == 0) pick_s = id[last];
        __syncthreads();
        if (t <= last && pr[t] >= r && (t == 0 || pr[t - 1] < r)) pick_s = id[t];
        __syncthreads();
    } else if (t == 0) {
        pick_s = id[0];
    }
    __syncthreads();
    if (t == 0) {
        int chosen = pick_s;
        st->token = chosen;
        seen[chosen] = 1;
        out_tokens[st->step] = chosen;
        st->step += 1;
        if (advance) st->pos += 1;
    }
}
"#;
