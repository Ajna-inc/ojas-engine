//! Kernels of the audio-token language model runner (`crate::tts_llm`): a Llama-architecture
//! decoder at batch one (and a few tokens at once for the prompt), working on the rounding points
//! of the model's own bfloat16 arithmetic so its choices agree with the reference's.
//!
//! The residual stream and every activation are f32 numbers holding bfloat16 values. Weights are
//! bfloat16 or int8 with a scale per 128 inputs. The per-step values (position, token, seen
//! flags) live in device memory so a recorded graph can replay the whole step.

pub const SRC: &str = r#"
#ifndef NW
#define NW 8
#endif
#ifndef UNR
#define UNR 2
#endif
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

// The rotation of a pair: each product and the sum rounded to bfloat16 (the Llama reference's arithmetic), or with
// ROPE_F32 computed in float32 and rounded once (the Cohere reference's).
#ifdef ROPE_F32
#define ROTATE(a, b, c, s, oa, ob) { oa = bfr(__fadd_rn(__fmul_rn(a, c), __fmul_rn(-(b), s))); ob = bfr(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s))); }
#else
#define ROTATE(a, b, c, s, oa, ob) { oa = bfr(bfr(a * c) + bfr(-(b) * s)); ob = bfr(bfr(b * c) + bfr(a * s)); }
#endif

// ---- weight readers: eight inputs of one row per call -------------------------------------------
struct WB {   // bfloat16, 16 bytes = 8 values per lane step
    typedef float Sc;
    __device__ __forceinline__ static int xidx(int i, int e) { return i * 8 + e; }
    __device__ __forceinline__ static void load(const void* W, const void* Sv, long long row, int K, int i, uint4& raw, float& sc) {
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
    __device__ __forceinline__ static float dot(const uint4& r, float sc, const unsigned short* xs, int i) {
        uint4 x = *((const uint4*)xs + i);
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
    typedef float Sc;
    __device__ __forceinline__ static int xidx(int i, int e) { return i * 16 + e; }
    __device__ __forceinline__ static void load(const void* W, const void* Sv, long long row, int K, int i, uint4& raw, float& sc) {
        raw = __ldg(((const uint4*)((const signed char*)W + row * K)) + i);
        sc = __ldg((const float*)Sv + row * (K >> 7) + (i >> 3));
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
    __device__ __forceinline__ static float dot(const uint4& r, float sc, const unsigned short* xs, int i) {
        uint4 xa = *((const uint4*)xs + 2 * i), xb = *((const uint4*)xs + 2 * i + 1);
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

// The prompt chunk (8 tokens): the inputs are already normalised.
// EPI 0: y = round(acc)         1: res += round(acc)  (rounded)       2: y = silu(gate) * up
template <class WT, int NB, int EPI>
__device__ void gemv_t(const void* W, const void* S, const void* W2, const void* S2, const float* x, float* y, float* res, int K, int N, int rnd) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    long long n = (long long)blockIdx.x * 8 + warp;
    if (n >= N) return;
    float acc[NB], acc2[NB];
    #pragma unroll
    for (int b = 0; b < NB; b++) { acc[b] = 0.f; acc2[b] = 0.f; }
    const int PER = WT::PER;
    int nv = K / PER;
    for (int i0 = 0; i0 < nv; i0 += 32 * 2) {
        uint4 r[2], r2[2];
        typename WT::Sc sc[2], sc2[2];
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            int i = i0 + u * 32 + lane;
            if (i < nv) {
                WT::load(W, S, n, K, i, r[u], sc[u]);
                if (EPI == 2) WT::load(W2, S2, n, K, i, r2[u], sc2[u]);
            }
        }
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            int i = i0 + u * 32 + lane;
            if (i >= nv) continue;
            float w[PER], w2[PER];
            WT::unpack(r[u], sc[u], w);
            if (EPI == 2) WT::unpack(r2[u], sc2[u], w2);
            #pragma unroll
            for (int b = 0; b < NB; b++) {
                float a = acc[b], a2 = acc2[b];
                #pragma unroll
                for (int q = 0; q < PER / 4; q++) {
                    float4 t = *(const float4*)(x + (long long)b * K + WT::xidx(i, 4 * q));
                    a = fmaf(w[4*q], t.x, a); a = fmaf(w[4*q+1], t.y, a); a = fmaf(w[4*q+2], t.z, a); a = fmaf(w[4*q+3], t.w, a);
                    if (EPI == 2) { a2 = fmaf(w2[4*q], t.x, a2); a2 = fmaf(w2[4*q+1], t.y, a2); a2 = fmaf(w2[4*q+2], t.z, a2); a2 = fmaf(w2[4*q+3], t.w, a2); }
                }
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
__device__ __forceinline__ void gemv1_t(const void* W, const void* S, const void* W2, const void* S2, const float* x, const float* nw,
                                        float* y, float* res, int K, int N, float eps, int rnd, int norm) {
    extern __shared__ __align__(16) unsigned short xs[];
    __shared__ float red[NW];
    __shared__ float rinv_s;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    long long n = (long long)blockIdx.x * NW + warp;
    const int PER = WT::PER;
    const int nv = K / PER;
    constexpr int U = UNR;
    uint4 r[U], r2[U];
    typename WT::Sc sc[U], sc2[U];
    bool act = n < N;
    if (act) {
        #pragma unroll
        for (int u = 0; u < U; u++) {
            int i = u * 32 + lane;
            if (i < nv) { WT::load(W, S, n, K, i, r[u], sc[u]); if (EPI == 2) WT::load(W2, S2, n, K, i, r2[u], sc2[u]); }
        }
    }
    float ss = 0.f;
    for (int k = threadIdx.x; k < K; k += NW * 32) {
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
            for (int w = 0; w < NW; w++) t += red[w];
            rinv_s = rsqrtf(t / (float)K + eps);
        }
        __syncthreads();
        float ri = rinv_s;
        for (int k = threadIdx.x; k < K; k += NW * 32) xs[k] = f2b(bfr(b2f(xs[k]) * ri) * nw[k]);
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
                acc += WT::dot(r[u], sc[u], xs, i);
                if (EPI == 2) acc2 += WT::dot(r2[u], sc2[u], xs, i);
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
extern "C" __global__ void __launch_bounds__(NW * 32) NAME(const void* W, const void* S, const void* W2, const void* S2, \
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
extern "C" __global__ void __launch_bounds__(256) NAME(const void* W, const void* S, const void* W2, const void* S2, \
    const float* x, const float* nw, float* y, float* res, int K, int N, float eps, int rnd, int norm) { \
    gemv_t<WT, NB, EPI>(W, S, W2, S2, x, y, res, K, N, rnd); }
GEMV(llm_gemv_bf_8, WB, 8, 0)
GEMV(llm_gemv_bf_8r, WB, 8, 1)
GEMV(llm_gemv_bf_8g, WB, 8, 2)
GEMV(llm_gemv_i8_8, W8, 8, 0)
GEMV(llm_gemv_i8_8r, W8, 8, 1)
GEMV(llm_gemv_i8_8g, W8, 8, 2)


// ---- 4-bit weights on the tensor cores ----------------------------------------------------------
// The weights are offset-binary nibbles (the signed value plus 8) packed as the A operand of
// mma.m16n8k16 (bfloat16 in, float32 out): a warp owns a tile of 16 rows, and one lane's 32-bit word
// holds the eight values of its four A registers for one k-step of 16 (register i: the low value at
// bits 4i, the high at 16 + 4i), so a word turns into a pair of bfloat16 numbers with one mask, one
// or and one fused multiply-add (the integer 128 + u in the mantissa, less 136). A 16-byte load
// is the four k-steps of one group of 64 inputs. Layout of the data: [tile][group][lane] uint4. The
// scales (one bfloat16 per row and group) are [tile][group][row % 8] words, row g in the low half and
// row g + 8 in the high half. The B operand is the input (column g is token g); one token uses column
// 0 only. The eight warps of a block split the groups of one tile and their partial sums are added
// in a fixed order at the end, so a result does not depend on the schedule.
__device__ __forceinline__ unsigned deq4(unsigned w, int sh) {
    unsigned v = ((w >> sh) & 0x000F000Fu) | 0x43004300u;
    unsigned r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(v), "r"(0x3F803F80u), "r"(0xC308C308u));
    return r;
}
__device__ __forceinline__ void mma16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#ifndef MU
#define MU 4
#endif

// EPI 0: y = round(acc)   1: res += round(acc) (rounded)   2: y = silu(gate) * up
// NB 1: the input is staged in shared memory as bfloat16 (normalised there when `norm`)
// NB 8: the inputs are the normalised rows of a prompt chunk, read from memory
template <int NB, int EPI>
__device__ __forceinline__ void gemvm_t(const void* W, const void* S, const void* W2, const void* S2, const float* x, const float* nw,
                                        float* y, float* res, int K, int N, float eps, int rnd, int norm) {
    extern __shared__ __align__(16) unsigned short xs[];
    __shared__ float red[NW];
    __shared__ float rinv_s;
    __shared__ float part[NW * 16 * NB * (EPI == 2 ? 2 : 1)];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x;
    const int nit = K >> 6;
    const uint4* wq = (const uint4*)W + (long long)tile * nit * 32 + lane;
    const unsigned* sq = (const unsigned*)S + (long long)tile * nit * 8 + g;
    const uint4* wq2 = (const uint4*)W2 + (long long)tile * nit * 32 + lane;
    const unsigned* sq2 = (const unsigned*)S2 + (long long)tile * nit * 8 + g;
    uint4 r[MU], r2[MU];
    unsigned sc[MU], sc2[MU];
    #pragma unroll
    for (int u = 0; u < MU; u++) {
        int it = warp + u * NW;
        if (it < nit) { r[u] = __ldg(wq + it * 32); sc[u] = __ldg(sq + it * 8); if (EPI == 2) { r2[u] = __ldg(wq2 + it * 32); sc2[u] = __ldg(sq2 + it * 8); } }
    }
    if (NB == 1) {
        float ss = 0.f;
        for (int k = threadIdx.x; k < K; k += NW * 32) {
            float v = x[k];
            ss += v * v;
            xs[k] = (unsigned short)(__float_as_uint(v) >> 16);
        }
        if (norm) {
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (lane == 0) red[warp] = ss;
            __syncthreads();
            if (threadIdx.x == 0) {
                float tt = 0.f;
                for (int w = 0; w < NW; w++) tt += red[w];
                rinv_s = rsqrtf(tt / (float)K + eps);
            }
            __syncthreads();
            float ri = rinv_s;
            for (int k = threadIdx.x; k < K; k += NW * 32) xs[k] = f2b(bfr(b2f(xs[k]) * ri) * nw[k]);
        }
        __syncthreads();
    }
    float tot[4], tot2[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) { tot[j] = 0.f; tot2[j] = 0.f; }
    for (int u0 = 0; u0 < (nit + NW - 1 - warp) / NW; u0 += MU) {
        if (u0 > 0) {
            #pragma unroll
            for (int u = 0; u < MU; u++) {
                int it = warp + (u0 + u) * NW;
                if (it < nit) { r[u] = __ldg(wq + it * 32); sc[u] = __ldg(sq + it * 8); if (EPI == 2) { r2[u] = __ldg(wq2 + it * 32); sc2[u] = __ldg(sq2 + it * 8); } }
            }
        }
        #pragma unroll
        for (int u = 0; u < MU; u++) {
            int it = warp + (u0 + u) * NW;
            if (it < nit) {
                float c[4] = {0.f, 0.f, 0.f, 0.f}, c2[4] = {0.f, 0.f, 0.f, 0.f};
                unsigned wd[4] = {r[u].x, r[u].y, r[u].z, r[u].w};
                unsigned wd2[4] = {r2[u].x, r2[u].y, r2[u].z, r2[u].w};
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    int kk = it * 64 + s * 16;
                    unsigned b0, b1;
                    if (NB == 1) {
                        b0 = *(const unsigned*)(xs + kk + 2 * t);
                        b1 = *(const unsigned*)(xs + kk + 2 * t + 8);
                        if (g != 0) { b0 = 0; b1 = 0; }
                    } else {
                        float2 f0 = *(const float2*)(x + (long long)g * K + kk + 2 * t);
                        float2 f1 = *(const float2*)(x + (long long)g * K + kk + 2 * t + 8);
                        b0 = __byte_perm(__float_as_uint(f0.x), __float_as_uint(f0.y), 0x7632);
                        b1 = __byte_perm(__float_as_uint(f1.x), __float_as_uint(f1.y), 0x7632);
                    }
                    mma16(c, deq4(wd[s], 0), deq4(wd[s], 4), deq4(wd[s], 8), deq4(wd[s], 12), b0, b1);
                    if (EPI == 2) mma16(c2, deq4(wd2[s], 0), deq4(wd2[s], 4), deq4(wd2[s], 8), deq4(wd2[s], 12), b0, b1);
                }
                float sa = __uint_as_float(sc[u] << 16), sb = __uint_as_float(sc[u] & 0xffff0000u);
                tot[0] = fmaf(c[0], sa, tot[0]); tot[1] = fmaf(c[1], sa, tot[1]);
                tot[2] = fmaf(c[2], sb, tot[2]); tot[3] = fmaf(c[3], sb, tot[3]);
                if (EPI == 2) {
                    float ta = __uint_as_float(sc2[u] << 16), tb = __uint_as_float(sc2[u] & 0xffff0000u);
                    tot2[0] = fmaf(c2[0], ta, tot2[0]); tot2[1] = fmaf(c2[1], ta, tot2[1]);
                    tot2[2] = fmaf(c2[2], tb, tot2[2]); tot2[3] = fmaf(c2[3], tb, tot2[3]);
                }
            }
        }
    }
    // partial sums: output (row, token) is held by the lane with g = row % 8 and t = token / 2
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        int tk = 2 * t + j;
        if (tk < NB) {
            part[(warp * 16 + g) * NB + tk] = tot[j];
            part[(warp * 16 + g + 8) * NB + tk] = tot[2 + j];
            if (EPI == 2) {
                part[NW * 16 * NB + (warp * 16 + g) * NB + tk] = tot2[j];
                part[NW * 16 * NB + (warp * 16 + g + 8) * NB + tk] = tot2[2 + j];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 16 * NB) {
        int row = threadIdx.x / NB, tk = threadIdx.x % NB;
        float v = 0.f, v2 = 0.f;
        #pragma unroll
        for (int w = 0; w < NW; w++) {
            v += part[(w * 16 + row) * NB + tk];
            if (EPI == 2) v2 += part[NW * 16 * NB + (w * 16 + row) * NB + tk];
        }
        long long o = (long long)tk * N + tile * 16 + row;
        if (EPI == 0) y[o] = rnd ? bfr(v) : v;
        else if (EPI == 1) res[o] = bfr(res[o] + bfr(v));
        else {
            float gg = bfr(v), uu = bfr(v2);
            float sg = bfr(gg / (1.f + expf(-gg)));
            y[o] = bfr(sg * uu);
        }
    }
}
#define GEMVM(NAME, NB, EPI) \
extern "C" __global__ void __launch_bounds__(NW * 32) NAME(const void* W, const void* S, const void* W2, const void* S2, \
    const float* x, const float* nw, float* y, float* res, int K, int N, float eps, int rnd, int norm) { \
    gemvm_t<NB, EPI>(W, S, W2, S2, x, nw, y, res, K, N, eps, rnd, norm); }
GEMVM(llm_gemv1_q4_0, 1, 0)
GEMVM(llm_gemv1_q4_1, 1, 1)
GEMVM(llm_gemv1_q4_2, 1, 2)
GEMVM(llm_gemv_q4_8, 8, 0)
GEMVM(llm_gemv_q4_8r, 8, 1)
GEMVM(llm_gemv_q4_8g, 8, 2)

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
        float oa, ob;
        ROTATE(a, b, c, s, oa, ob);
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


// The decode step's attention for one token, with the rotation of the query and key heads and the
// cache write folded in (the four query heads of a key head each write the same values).
// grid (NH), 256 threads; HD = 128.
extern "C" __global__ void __launch_bounds__(256) llm_attn1(const float* __restrict__ qkv, unsigned short* kc, unsigned short* vc,
                                                           const St* st, const float* inv_freq, float* out,
                                                           int NH, int KV, int maxlen, float scale) {
    extern __shared__ float sm[];            // scores [len], then q [128], then partial sums [16][128]
    __shared__ float red[8];
    int h = blockIdx.x;
    int pos = st->pos;
    int len = pos + 1;
    int kh = h / (NH / KV);
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float* qs = sm + ((maxlen + 3) & ~3);
    float* part = qs + 128;
    unsigned short* kb = kc + (long long)kh * maxlen * 128;
    unsigned short* vb = vc + (long long)kh * maxlen * 128;
    if (tid < 64) {
        float ang = (float)pos * inv_freq[tid];
        float c = bfr(cosf(ang)), s = bfr(sinf(ang));
        const float* qp = qkv + h * 128;
        float a = qp[tid], b = qp[tid + 64];
        float oa, ob;
        ROTATE(a, b, c, s, oa, ob);
        qs[tid] = oa;
        qs[tid + 64] = ob;
        const float* kp = qkv + (NH + kh) * 128;
        a = kp[tid]; b = kp[tid + 64];
        ROTATE(a, b, c, s, oa, ob);
        kb[(long long)pos * 128 + tid] = f2b(oa);
        kb[(long long)pos * 128 + tid + 64] = f2b(ob);
    } else if (tid < 192) {
        int d = tid - 64;
        vb[(long long)pos * 128 + d] = f2b(qkv[(NH + KV + kh) * 128 + d]);
    }
    __syncthreads();
    // scores: one key per thread
    for (int j = tid; j < len; j += 256) {
        const uint4* kr = (const uint4*)(kb + (long long)j * 128);
        float s0 = 0.f, s1 = 0.f;
        #pragma unroll
        for (int c = 0; c < 16; c++) {
            uint4 r = kr[c];
            const float4* q4 = (const float4*)(qs + c * 8);
            float4 qa = q4[0], qb = q4[1];
            s0 = fmaf(qa.x, __uint_as_float(r.x << 16), s0); s1 = fmaf(qa.y, __uint_as_float(r.x & 0xffff0000u), s1);
            s0 = fmaf(qa.z, __uint_as_float(r.y << 16), s0); s1 = fmaf(qa.w, __uint_as_float(r.y & 0xffff0000u), s1);
            s0 = fmaf(qb.x, __uint_as_float(r.z << 16), s0); s1 = fmaf(qb.y, __uint_as_float(r.z & 0xffff0000u), s1);
            s0 = fmaf(qb.z, __uint_as_float(r.w << 16), s0); s1 = fmaf(qb.w, __uint_as_float(r.w & 0xffff0000u), s1);
        }
        sm[j] = (s0 + s1) * scale;
    }
    __syncthreads();
    float m = -3.4e38f;
    for (int j = tid; j < len; j += 256) m = fmaxf(m, sm[j]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < 8; w++) m = fmaxf(m, red[w]);
    __syncthreads();
    float sum = 0.f;
    for (int j = tid; j < len; j += 256) { float e = expf(sm[j] - m); sm[j] = e; sum += e; }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    sum = 0.f;
    for (int w = 0; w < 8; w++) sum += red[w];
    // PV: thread (rg = tid / 16, dg = tid % 16) takes eight dims of every 16th position
    int rg = tid >> 4, dg = tid & 15;
    float acc[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) acc[e] = 0.f;
    #pragma unroll 4
    for (int j = rg; j < len; j += 16) {
        uint4 r = *((const uint4*)(vb + (long long)j * 128) + dg);
        float p = sm[j];
        acc[0] = fmaf(p, __uint_as_float(r.x << 16), acc[0]); acc[1] = fmaf(p, __uint_as_float(r.x & 0xffff0000u), acc[1]);
        acc[2] = fmaf(p, __uint_as_float(r.y << 16), acc[2]); acc[3] = fmaf(p, __uint_as_float(r.y & 0xffff0000u), acc[3]);
        acc[4] = fmaf(p, __uint_as_float(r.z << 16), acc[4]); acc[5] = fmaf(p, __uint_as_float(r.z & 0xffff0000u), acc[5]);
        acc[6] = fmaf(p, __uint_as_float(r.w << 16), acc[6]); acc[7] = fmaf(p, __uint_as_float(r.w & 0xffff0000u), acc[7]);
    }
    #pragma unroll
    for (int e = 0; e < 8; e++) part[rg * 128 + dg * 8 + e] = acc[e];
    __syncthreads();
    if (tid < 128) {
        float t = 0.f;
        #pragma unroll
        for (int g = 0; g < 16; g++) t += part[g * 128 + tid];
        out[h * 128 + tid] = bfr(t / sum);
    }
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
                                                            int* out_tokens, float temp, float top_p, int advance, int top_k) {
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
        float e = (v[t] > -1e38f && (top_k <= 0 || t < top_k)) ? expf((v[t] - m) / temp) : 0.f;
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

// The choice made exactly over every row (no candidate list): temperature, then the nucleus of mass `top_p`, then a draw. One block
// of 1024 threads; each holds up to 16 consecutive rows in registers. The nucleus is the set of rows at or above the highest value
// whose mass still reaches `top_p` of the total (found by bisection on the value; rows tied at the boundary are all kept), and the
// draw walks the kept rows in id order. For distributions that are flat over thousands of rows, as audio codes are, a short
// candidate list would change the distribution.
extern "C" __global__ void __launch_bounds__(1024) llm_pick_exact(const float* logits, unsigned char* seen, St* st, int* out_tokens,
                                                                 int rows, int lo, float rep, float temp, float top_p, int advance, int top_k) {
    __shared__ float red[32];
    __shared__ float bc;
    __shared__ int pick_s, best_id;
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5;
    const int per = (rows + 1023) / 1024, r0 = t * per;
    float v[16], w[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        v[j] = -3.4e38f;
        if (j < per && r0 + j < rows) {
            float x = logits[r0 + j];
            if (x > -1e38f && seen[lo + r0 + j]) x = x > 0.f ? x / rep : x * rep;
            v[j] = x;
        }
    }
    if (t == 0) { pick_s = 0x7fffffff; best_id = 0x7fffffff; }
    // block-wide reductions through shared memory
    #define BLOCK_REDUCE(var, init, op, shfl) { float x_ = var; for (int o = 16; o > 0; o >>= 1) { float y_ = __shfl_xor_sync(0xffffffffu, x_, o); x_ = shfl; } \
        if (lane == 0) red[wp] = x_; __syncthreads(); if (wp == 0) { x_ = red[lane]; for (int o = 16; o > 0; o >>= 1) { float y_ = __shfl_xor_sync(0xffffffffu, x_, o); x_ = shfl; } \
        if (lane == 0) bc = x_; } __syncthreads(); var = bc; __syncthreads(); }
    float m = -3.4e38f, vmin = 3.4e38f;
    #pragma unroll
    for (int j = 0; j < 16; j++) { m = fmaxf(m, v[j]); if (v[j] > -1e38f) vmin = fminf(vmin, v[j]); }
    BLOCK_REDUCE(m, -3.4e38f, max, fmaxf(x_, y_))
    BLOCK_REDUCE(vmin, 3.4e38f, min, fminf(x_, y_))
    #pragma unroll
    for (int j = 0; j < 16; j++) if (v[j] == m) atomicMin(&best_id, lo + r0 + j);
    if (top_k > 0) {
        // only the `top_k` highest values (all of those tied with the last) stay: bisection on the value that leaves that many at or above it
        float klo = vmin, khi = m;
        for (int it = 0; it < 30; it++) {
            float mid = 0.5f * (klo + khi);
            float cnt = 0.f;
            #pragma unroll
            for (int j = 0; j < 16; j++) cnt += v[j] >= mid ? 1.f : 0.f;
            BLOCK_REDUCE(cnt, 0.f, add, x_ + y_)
            if (cnt >= (float)top_k) klo = mid; else khi = mid;
        }
        #pragma unroll
        for (int j = 0; j < 16; j++) if (v[j] < klo) v[j] = -3.4e38f;
    }
    float ssum = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; j++) { w[j] = v[j] > -1e38f ? expf((v[j] - m) / temp) : 0.f; ssum += w[j]; }
    BLOCK_REDUCE(ssum, 0.f, add, x_ + y_)
    float target = top_p * ssum;
    float lo_v = vmin, hi_v = m;
    if (top_k > 0) {
        float cut = 3.4e38f;
        #pragma unroll
        for (int j = 0; j < 16; j++) if (v[j] > -1e38f) cut = fminf(cut, v[j]);
        BLOCK_REDUCE(cut, 3.4e38f, min, fminf(x_, y_))
        lo_v = cut;
    }
    if (temp > 0.f && top_p < 1.f) {
        for (int it = 0; it < 30; it++) {
            float mid = 0.5f * (lo_v + hi_v);
            float part = 0.f;
            #pragma unroll
            for (int j = 0; j < 16; j++) part += v[j] >= mid ? w[j] : 0.f;
            BLOCK_REDUCE(part, 0.f, add, x_ + y_)
            if (part >= target) lo_v = mid; else hi_v = mid;
        }
    }
    float mine = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; j++) mine += (v[j] >= lo_v && v[j] > -1e38f) ? w[j] : 0.f;
    // inclusive scan of the per-thread kept mass
    float x = mine;
    for (int o = 1; o < 32; o <<= 1) { float y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) red[wp] = x;
    __syncthreads();
    if (wp == 0) {
        float q = red[lane];
        for (int o = 1; o < 32; o <<= 1) { float y = __shfl_up_sync(0xffffffffu, q, o); if (lane >= o) q += y; }
        red[lane] = q;
    }
    __syncthreads();
    float incl = x + (wp > 0 ? red[wp - 1] : 0.f);
    float total = red[31];
    __shared__ float u_s;
    if (t == 0) {
        unsigned long long z = ((unsigned long long)(unsigned)st->seed << 32) + (unsigned)st->step + 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
        u_s = ((float)(z >> 40) + 0.5f) * (1.0f / 16777216.0f);
    }
    __syncthreads();
    float r = u_s * total, c = incl - mine;
    if (r >= c && r < incl) {
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            if (v[j] >= lo_v && v[j] > -1e38f) {
                c += w[j];
                if (r < c) { atomicMin(&pick_s, lo + r0 + j); break; }
            }
        }
    }
    __syncthreads();
    if (t == 0) {
        int chosen = pick_s != 0x7fffffff ? pick_s : best_id;
        st->token = chosen;
        seen[chosen] = 1;
        out_tokens[st->step] = chosen;
        st->step += 1;
        if (advance) st->pos += 1;
    }
}

// ---- Cohere-style blocks (Rumik) ---------------------------------------------------------------------

// y[t] = bfloat16(weight * layernorm(x[t])) (no bias), the statistics in float32. grid (tokens).
extern "C" __global__ void __launch_bounds__(256) llm_layernorm(const float* x, const float* nw, float* y, int K, float eps) {
    __shared__ float red[8];
    __shared__ float stat[2];
    const float* xr = x + (long long)blockIdx.x * K;
    float s = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) s += xr[k];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int w = 0; w < 8; w++) t += red[w]; stat[0] = t / (float)K; }
    __syncthreads();
    float mean = stat[0];
    float v = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) { float d = xr[k] - mean; v += d * d; }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int w = 0; w < 8; w++) t += red[w]; stat[1] = rsqrtf(t / (float)K + eps); }
    __syncthreads();
    float inv = stat[1];
    for (int k = threadIdx.x; k < K; k += 256) y[(long long)blockIdx.x * K + k] = bfr(nw[k] * ((xr[k] - mean) * inv));
}

// The stop predictor's first layer: LayerNorm (weight, bias) of the final hidden state x [K], a linear map to
// H outputs and GELU, into hid [H]. p holds the norm weight [K], bias [K], then W1 [H][K] as bfloat16 halves
// (after 2K floats), then b1 [H] as floats. One warp per output; grid (H / 8) blocks of 256 threads.
extern "C" __global__ void __launch_bounds__(256) rumik_stop1(const float* x, const float* p, const unsigned short* w1, const float* b1, float* hid, int K, int H, float eps) {
    extern __shared__ float hn[];
    __shared__ float red[8];
    __shared__ float stat[2];
    float s = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) s += x[k];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int w = 0; w < 8; w++) t += red[w]; stat[0] = t / (float)K; }
    __syncthreads();
    float mean = stat[0], v = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) { float d = x[k] - mean; v += d * d; }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int w = 0; w < 8; w++) t += red[w]; stat[1] = rsqrtf(t / (float)K + eps); }
    __syncthreads();
    float inv = stat[1];
    for (int k = threadIdx.x; k < K; k += 256) hn[k] = bfr(p[k] * ((x[k] - mean) * inv) + p[K + k]);
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + warp;
    if (n >= H) return;
    float a = 0.f;
    for (int k = lane; k < K; k += 32) a = fmaf(b2f(w1[(long long)n * K + k]), hn[k], a);
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) {
        float h = bfr(bfr(a) + b1[n]);
        hid[n] = bfr(0.5f * h * (1.0f + erff(h * 0.70710678118f)));
    }
}

// The stop predictor's second layer and the decision: flag = (sigmoid(w2 . hid + b2) > 0.5). One block.
extern "C" __global__ void __launch_bounds__(256) rumik_stop2(const float* hid, const float* w2, float* flag, int H, float b2) {
    __shared__ float red[8];
    float a = 0.f;
    for (int k = threadIdx.x; k < H; k += 256) a += hid[k] * w2[k];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < 8; w++) t += red[w];
        t = bfr(t + b2);
        flag[0] = t > 0.f ? 1.f : 0.f;
        flag[1] = t;
    }
}

// Before the choice: ids that are not audio units or the end token cannot be chosen, and the end token not
// before `min_new` tokens have been written (logits cover ids lo .. lo + rows).
extern "C" __global__ void rumik_mask(float* logits, const St* st, int lo, int rows, int from, int to, int end_id, int min_new) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int id = lo + r;
    if ((id >= from && id <= to) || (id == end_id && st->step < min_new)) logits[r] = -3.0e38f;
}

// After the choice: when the stop predictor fired at a step past `min_new`, the token written is the end token.
extern "C" __global__ void rumik_apply_stop(St* st, int* out_tokens, const float* flag, int end_id, int min_new) {
    int s = st->step - 1;
    if (threadIdx.x == 0 && flag[0] > 0.5f && s >= min_new) {
        st->token = end_id;
        out_tokens[s] = end_id;
    }
}
"#;
