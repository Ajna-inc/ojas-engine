//! TinyASR's Zipformer2 encoder on CUDA: the convolutional front end (as products over gathered patches),
//! the relative-position attention that one set of weights shares between its three users, the
//! depthwise-convolution modules, the bypass steps and the stack down/up-sampling. The big products are f16
//! tensor-core matmuls (`ta_gemm_*`, 128 x 128 tiles, f32 sums) whose epilogues do the bias, the Swoosh
//! activations and the residual add; everything else is small row-wise kernels on f32 rows with an f16 copy
//! kept for the next matmul.
//!
//! | entry           | buffers                                              | scalars                              |
//! |-----------------|------------------------------------------------------|--------------------------------------|
//! | ta_gemm_*       | x(h), w(h), o0, o1, o2, bias                         | k, n, m, has_bias                    |
//! | ta_im2col0      | feats, out(h)                                        | rows_out, t                          |
//! | ta_im2col       | src(h), dst(h)                                       | t_in, f_in, cin, st, sf, pf, to, fo  |
//! | ta_dw7          | in(h), out(h), w, b                                  | rows (time)                          |
//! | ta_norm_in      | xf, bias, lang, x, xh                                | d, scale                             |
//! | ta_pe           | out(h)                                               | np, t, dim                           |
//! | ta_attn_w       | y, pos, w                                            | t, heads, qd, pd, ywidth             |
//! | ta_wv           | w, v, mult, out(h)                                   | t, dv, vs, voff, mstride, mult, heads|
//! | ta_nl_prep      | z, xs                                                | t, hid                               |
//! | ta_glu          | z, g                                                 | t, d                                 |
//! | ta_dwconv       | g, cw, cb, kw, kb, scale, out(h)                     | t, d, k                              |
//! | ta_bypass       | orig, x, scale, xh                                   | t, d                                 |
//! | ta_norm_bypass  | x, orig, norm_bias, bypass, out, out(h)              | d, norm_scale                        |
//! | ta_down         | x, w, y, yh                                          | t, d, ds, dt, want_h                 |
//! | ta_up_combine   | orig, y, combine, out                                | t, d, ds                             |
//! | ta_convert_dim  | src, dst, dst(h)                                     | t, ds, dd                            |
//! | ta_copy_cols    | src, dst                                             | rows, sd, a, b, dd, off              |

pub const NAMES: &[&str] = &[
    "ta_gemm_h", "ta_gemm_swl", "ta_gemm_swr", "ta_gemm_f32", "ta_gemm_resid", "ta_gemm_resid_h",
    "ta_gemm_h_s", "ta_gemm_swl_s", "ta_gemm_swr_s", "ta_gemm_f32_s", "ta_gemm_resid_s", "ta_gemm_resid_h_s",
    "ta_im2col0", "ta_im2col", "ta_dw7", "ta_norm_in", "ta_pe", "ta_attn_w", "ta_wv", "ta_nl_prep", "ta_glu",
    "ta_dwconv", "ta_bypass", "ta_norm_bypass", "ta_down", "ta_up_combine", "ta_convert_dim", "ta_copy_cols",
];

/// Dynamic shared memory of the matmul entries: three stages of a 128 x 32 tile of each operand (the `_s` entries: 64 x 32).
pub const GEMM_SHARED: u32 = 3 * 2 * 128 * 40 * 2;
pub const GEMM_SHARED_S: u32 = 3 * 2 * 64 * 40 * 2;
/// Rows of attention weights a block of `ta_attn_w` holds at once.
pub const ATTN_TQ: usize = 4;

pub const BODY: &str = r#"
__device__ __forceinline__ float ta_softplus(float x) { return fmaxf(x, 0.0f) + logf(1.0f + expf(-fabsf(x))); }
__device__ __forceinline__ float ta_swl(float v) { return ta_softplus(v - 4.0f) - 0.08f * v - 0.035f; }
__device__ __forceinline__ float ta_swr(float v) { return ta_softplus(v - 1.0f) - 0.08f * v - 0.3132617f; }
__device__ __forceinline__ float ta_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

// ---------------------------------------------------------------------------------------
// ta_gemm_*: y[M,N] = x[M,K] . W[N,K]^T with f16 on both sides and f32 sums on m16n8k16 tensor cores
// (the tile, stages and fragment layout of wh_gemm). K is a multiple of 8, N even.
// ---------------------------------------------------------------------------------------
#define TA_SROW 40
#define TA_H 0
#define TA_SWL 1
#define TA_SWR 2
#define TA_F32 3
#define TA_RESID 4
#define TA_RESID_H 5

// BM x BN tile; a warp takes 32 rows and 64 (BN = 128) or 32 (BN = 64) columns.
template <int EPI, int BM, int BN>
__device__ __forceinline__ void ta_gemm(const __half* x, const __half* w, void* o0, const void* o1, __half* o2,
    const float* bias, int K, int N, int M, int has_bias) {
    extern __shared__ __align__(16) __half ta_smem[];
    constexpr int WTN = BN == 128 ? 64 : 32;
    constexpr int NI = WTN / 8;
    constexpr int WARPS_M = BM / 32, WARPS_N = BN / WTN;
    constexpr int THREADS = 32 * WARPS_M * WARPS_N;
    constexpr int STAGE = (BM + BN) * TA_SROW;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, R = lane >> 2, Q = lane & 3;
    const int nN = gridDim.x, nM = gridDim.y;
    const int lin = blockIdx.y * nN + blockIdx.x;
    const int per_group = 8 * nN;
    const int first_m = (lin / per_group) * 8;
    const int gsz = min(nM - first_m, 8);
    const int in_g = lin % per_group;
    const int m0 = (first_m + in_g % gsz) * BM;
    const int n0 = (in_g / gsz) * BN;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M;
    const int nk = (K + 31) / 32;

    float acc[2][NI][4];
    #pragma unroll
    for (int a = 0; a < 2; a++)
        #pragma unroll
        for (int b = 0; b < NI; b++)
            #pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;

    auto load = [&](int st, int k0) {
        __half* sA = ta_smem + st * STAGE;
        __half* sB = sA + BM * TA_SROW;
        #pragma unroll
        for (int i = 0; i < (BM * 4) / THREADS; i++) {
            int idx = tid + i * THREADS, r = idx >> 2, seg = idx & 3, k = k0 + seg * 8;
            int m = m0 + r;
            int ba = (m < M && k < K) ? 16 : 0;
            const __half* sa = x + (ba ? (long long)m * K + k : 0);
            unsigned da = (unsigned)__cvta_generic_to_shared(&sA[r * TA_SROW + seg * 8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(da), "l"(sa), "r"(ba));
        }
        #pragma unroll
        for (int i = 0; i < (BN * 4) / THREADS; i++) {
            int idx = tid + i * THREADS, r = idx >> 2, seg = idx & 3, k = k0 + seg * 8;
            int n = n0 + r;
            int bb = (n < N && k < K) ? 16 : 0;
            const __half* sb = w + (bb ? (long long)n * K + k : 0);
            unsigned db = (unsigned)__cvta_generic_to_shared(&sB[r * TA_SROW + seg * 8]);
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
        const __half* A = ta_smem + (kt % 3) * STAGE;
        const __half* B = A + BM * TA_SROW;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            unsigned a[2][4], b[NI][2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const __half* ap = A + (wm * 32 + mi * 16 + (lane & 15)) * TA_SROW + ks + (lane >> 4) * 8;
                unsigned sa = (unsigned)__cvta_generic_to_shared(ap);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"(sa));
            }
            #pragma unroll
            for (int ni = 0; ni < NI; ni += 2) {
                const __half* bp = B + (wn * WTN + ni * 8 + (lane >> 4) * 8 + (lane & 7)) * TA_SROW
                    + ks + ((lane >> 3) & 1) * 8;
                unsigned sb = (unsigned)__cvta_generic_to_shared(bp);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b[ni][0]), "=r"(b[ni][1]), "=r"(b[ni + 1][0]), "=r"(b[ni + 1][1]) : "r"(sb));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int ni = 0; ni < NI; ni++)
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[ni][0]), "r"(b[ni][1]));
        }
    }
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            int m = m0 + wm * 32 + mi * 16 + hh * 8 + R;
            if (m >= M) continue;
            #pragma unroll
            for (int ni = 0; ni < NI; ni++) {
                int n = n0 + wn * WTN + ni * 8 + 2 * Q;
                if (n >= N) continue;
                float v0 = acc[mi][ni][hh * 2], v1 = acc[mi][ni][hh * 2 + 1];
                if (has_bias) { v0 += bias[n]; v1 += bias[n + 1]; }
                long long at = (long long)m * N + n;
                if (EPI == TA_H) {
                    *(__half2*)((__half*)o0 + at) = __floats2half2_rn(v0, v1);
                } else if (EPI == TA_SWL) {
                    *(__half2*)((__half*)o0 + at) = __floats2half2_rn(ta_swl(v0), ta_swl(v1));
                } else if (EPI == TA_SWR) {
                    *(__half2*)((__half*)o0 + at) = __floats2half2_rn(ta_swr(v0), ta_swr(v1));
                } else if (EPI == TA_F32) {
                    *(float2*)((float*)o0 + at) = make_float2(v0, v1);
                } else if (EPI == TA_RESID) {
                    float2 r = *(const float2*)((const float*)o1 + at);
                    float2 o = make_float2(r.x + v0, r.y + v1);
                    *(float2*)((float*)o0 + at) = o;
                    *(__half2*)(o2 + at) = __floats2half2_rn(o.x, o.y);
                } else {
                    __half2 r = *(const __half2*)((const __half*)o1 + at);
                    *(__half2*)((__half*)o0 + at) = __floats2half2_rn(v0 + __low2float(r), v1 + __high2float(r));
                }
            }
        }
}

#define TA_ENTRY(NAME, EPI) \
extern "C" __global__ void __launch_bounds__(256) NAME(const __half* x, \
    const __half* w, void* o0, const void* o1, __half* o2, const float* bias, int K, int N, int M, int has_bias) { \
    ta_gemm<EPI, 128, 128>(x, w, o0, o1, o2, bias, K, N, M, has_bias); } \
extern "C" __global__ void __launch_bounds__(128) NAME##_s(const __half* x, \
    const __half* w, void* o0, const void* o1, __half* o2, const float* bias, int K, int N, int M, int has_bias) { \
    ta_gemm<EPI, 64, 64>(x, w, o0, o1, o2, bias, K, N, M, has_bias); }
TA_ENTRY(ta_gemm_h, TA_H)
TA_ENTRY(ta_gemm_swl, TA_SWL)
TA_ENTRY(ta_gemm_swr, TA_SWR)
TA_ENTRY(ta_gemm_f32, TA_F32)
TA_ENTRY(ta_gemm_resid, TA_RESID)
TA_ENTRY(ta_gemm_resid_h, TA_RESID_H)

// ---------------------------------------------------------------------------------------
// front end
// ---------------------------------------------------------------------------------------
// The first 3x3 convolution's patches: row (i * 80 + j) holds the 9 taps of feature frame i + a, bin j + b - 1
// (zero outside the 80 bins), then 7 zeros: 16 f16 a row.
extern "C" __global__ void ta_im2col0(const float* feats, __half* out, unsigned rows, unsigned t) {
    unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    unsigned i = r / 80, j = r % 80;
    __align__(16) __half v[16];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
            int ff = (int)j + b - 1;
            float x = (ff >= 0 && ff < 80 && i + a < t) ? feats[(size_t)(i + a) * 80 + ff] : 0.0f;
            v[a * 3 + b] = __float2half(x);
        }
    for (int c = 9; c < 16; c++) v[c] = __float2half(0.0f);
    uint4* o = (uint4*)(out + (size_t)r * 16);
    o[0] = ((uint4*)v)[0];
    o[1] = ((uint4*)v)[1];
}

// Patches of a channels-last image (t_in x f_in x cin), 3x3, time stride st, frequency stride sf and padding pf:
// row (i * fo + j), column (a * 3 + b) * cin + ci. One thread a (row, tap, 8 channels) piece.
extern "C" __global__ void ta_im2col(const __half* src, __half* dst, unsigned t_in, unsigned f_in, unsigned cin,
    unsigned st, unsigned sf, unsigned pf, unsigned to, unsigned fo) {
    unsigned per = cin / 8;
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)to * fo * 9 * per;
    if (g >= total) return;
    unsigned p = (unsigned)(g % per);
    unsigned long long rt = g / per;
    unsigned tap = (unsigned)(rt % 9);
    unsigned long long row = rt / 9;
    unsigned i = (unsigned)(row / fo), j = (unsigned)(row % fo);
    unsigned a = tap / 3, b = tap % 3;
    int ff = (int)(j * sf + b) - (int)pf;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (ff >= 0 && ff < (int)f_in) v = *(const uint4*)(src + ((size_t)(i * st + a) * f_in + ff) * cin + p * 8);
    *(uint4*)(dst + row * (9 * cin) + tap * cin + p * 8) = v;
}

// The ConvNeXt depthwise 7 x 7 convolution over the 19 x 128 image of each time row (zero outside, in time and
// in frequency): one block a (time row, frequency row), a thread a channel.
extern "C" __global__ void __launch_bounds__(128) ta_dw7(const __half* in, __half* out, const float* w, const float* b,
    unsigned t) {
    unsigned row = blockIdx.x, i = row / 19, f = row % 19, c = threadIdx.x;
    float a = b[c];
    for (int dt = 0; dt < 7; dt++) {
        int ti = (int)i + dt - 3;
        if (ti < 0 || ti >= (int)t) continue;
        for (int df = 0; df < 7; df++) {
            int ff = (int)f + df - 3;
            if (ff < 0 || ff >= 19) continue;
            a += w[(dt * 7 + df) * 128 + c] * __half2float(in[((size_t)ti * 19 + ff) * 128 + c]);
        }
    }
    out[(size_t)row * 128 + c] = __float2half(a);
}

// One block a row; block-wide sum of x.
__device__ __forceinline__ float ta_block_sum(float v, float* part) {
    v = warp_all_sum(v);
    unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) part[w] = v;
    __syncthreads();
    float s = 0.0f;
    for (unsigned i = 0; i < (blockDim.x >> 5); i++) s += part[i];
    return s;
}

// BiasNorm of the front end's output, the language vector added; the f32 rows and their f16 copy.
extern "C" __global__ void __launch_bounds__(256) ta_norm_in(const float* xf, const float* bias, const float* lang,
    float* x, __half* xh, unsigned d, float scale) {
    __shared__ float part[32];
    const float* r = xf + (size_t)blockIdx.x * d;
    float s = 0.0f;
    for (unsigned c = threadIdx.x; c < d; c += blockDim.x) { float v = r[c] - bias[c]; s += v * v; }
    s = ta_block_sum(s, part);
    float f = scale / sqrtf(s / (float)d);
    for (unsigned c = threadIdx.x; c < d; c += blockDim.x) {
        float v = r[c] * f + lang[c];
        x[(size_t)blockIdx.x * d + c] = v;
        xh[(size_t)blockIdx.x * d + c] = __float2half(v);
    }
}

// ---------------------------------------------------------------------------------------
// attention
// ---------------------------------------------------------------------------------------
// Compact relative positional encodings of the relative positions -(t-1) ..= t-1, f16.
extern "C" __global__ void ta_pe(__half* out, unsigned np, unsigned t, unsigned dim) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned half_dim = dim / 2;
    if (g >= np * half_dim) return;
    unsigned n = g / half_dim, f = g % half_dim;
    float v = (float)n - (float)(t - 1);
    float cl = sqrtf((float)dim);
    float sg = v < 0.0f ? -1.0f : 1.0f;
    float xc = cl * sg * (logf(fabsf(v) + cl) - logf(cl));
    float ls = (float)dim / (2.0f * 3.14159265358979f);
    float a = atanf(xc / ls);
    float sn, cs;
    sincosf(a * (float)(f + 1), &sn, &cs);
    out[(size_t)n * dim + 2 * f] = __float2half(cs);
    // the last column is 1 (it replaces the last sine)
    out[(size_t)n * dim + 2 * f + 1] = __float2half(f + 1 == half_dim ? 1.0f : sn);
}

#define TA_TQ 4
// Attention weights of every head: softmax over keys of q.k plus the position term, for TA_TQ queries a block.
// y rows: [q (heads * qd) | k (heads * qd) | pos queries (heads * pd)]; pos: the projected encodings [2t-1, heads * pd].
// f16 w[(h * t + i) * tp + j], tp = t rounded up to 8, the padding zero.
extern "C" __global__ void __launch_bounds__(256) ta_attn_w(const float* y, const float* pos, __half* w,
    unsigned t, unsigned H, unsigned qd, unsigned pd, unsigned yw) {
    extern __shared__ float ta_sc[];
    const unsigned tp = (t + 7) & ~7u;
    __shared__ float qs[TA_TQ][64];
    __shared__ float pqs[TA_TQ][8];
    __shared__ float red[32];
    const unsigned h = blockIdx.y, i0 = blockIdx.x * TA_TQ, tid = threadIdx.x;
    const unsigned qdim = H * qd;
    for (unsigned e = tid; e < TA_TQ * qd; e += blockDim.x) {
        unsigned q = e / qd, c = e % qd;
        qs[q][c] = (i0 + q < t) ? y[(size_t)(i0 + q) * yw + h * qd + c] : 0.0f;
    }
    for (unsigned e = tid; e < TA_TQ * pd; e += blockDim.x) {
        unsigned q = e / pd, c = e % pd;
        pqs[q][c] = (i0 + q < t) ? y[(size_t)(i0 + q) * yw + 2 * qdim + h * pd + c] : 0.0f;
    }
    __syncthreads();
    const unsigned pw = H * pd;
    for (unsigned j = tid; j < t; j += blockDim.x) {
        float acc[TA_TQ];
        #pragma unroll
        for (int q = 0; q < TA_TQ; q++) acc[q] = 0.0f;
        const float* kj = y + (size_t)j * yw + qdim + h * qd;
        for (unsigned c = 0; c < qd; c += 4) {
            float4 k4 = *(const float4*)(kj + c);
            #pragma unroll
            for (int q = 0; q < TA_TQ; q++)
                acc[q] += qs[q][c] * k4.x + qs[q][c + 1] * k4.y + qs[q][c + 2] * k4.z + qs[q][c + 3] * k4.w;
        }
        #pragma unroll
        for (int q = 0; q < TA_TQ; q++) {
            unsigned i = i0 + q;
            if (i < t) {
                const float* pj = pos + (size_t)(t - 1 - i + j) * pw + h * pd;
                for (unsigned c = 0; c < pd; c++) acc[q] += pqs[q][c] * pj[c];
                ta_sc[q * t + j] = acc[q];
            }
        }
    }
    __syncthreads();
    for (int q = 0; q < TA_TQ; q++) {
        unsigned i = i0 + q;
        if (i >= t) break;
        float m = -3.0e38f;
        for (unsigned j = tid; j < t; j += blockDim.x) m = fmaxf(m, ta_sc[q * t + j]);
        // block max
        {
            float v = m;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
            __syncthreads();
            if ((tid & 31) == 0) red[tid >> 5] = v;
            __syncthreads();
            v = -3.0e38f;
            for (unsigned k = 0; k < (blockDim.x >> 5); k++) v = fmaxf(v, red[k]);
            m = v;
        }
        float s = 0.0f;
        for (unsigned j = tid; j < t; j += blockDim.x) { float e = expf(ta_sc[q * t + j] - m); ta_sc[q * t + j] = e; s += e; }
        s = ta_block_sum(s, red);
        float inv = 1.0f / s;
        __half* wr = w + ((size_t)h * t + i) * tp;
        for (unsigned j = tid; j < tp; j += blockDim.x) wr[j] = __float2half(j < t ? ta_sc[q * t + j] * inv : 0.0f);
    }
}

#define TA_WM 64
#define TA_WS 40
// out[i, h * dv + c] = (sum_j w[h][i][j] * v[j * vs + voff + h * dv + c]) * mult[i * mstride + h * dv + c], f16 in and out,
// as tensor-core products: a block takes 64 queries of a head and 64 columns (blockIdx.z), keys 32 at a time.
extern "C" __global__ void __launch_bounds__(128) ta_wv(const __half* w, const __half* v, const float* mult, __half* out,
    unsigned t, unsigned dv, unsigned vs, unsigned voff, unsigned mstride, unsigned has_mult, unsigned H) {
    __shared__ __align__(16) __half Ws[TA_WM * TA_WS];
    __shared__ __align__(16) __half Vs[64 * TA_WS];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    const unsigned i0 = blockIdx.x * TA_WM, h = blockIdx.y, n0 = blockIdx.z * 64;
    const unsigned ncols = min(64u, dv - n0);
    const unsigned tp = (t + 7) & ~7u;
    const __half* wh = w + (size_t)h * t * tp;
    float acc[8][4];
    #pragma unroll
    for (int a = 0; a < 8; a++) { acc[a][0] = 0.f; acc[a][1] = 0.f; acc[a][2] = 0.f; acc[a][3] = 0.f; }
    for (unsigned j0 = 0; j0 < t; j0 += 32) {
        for (unsigned e = tid; e < TA_WM * 4; e += 128) {
            unsigned r = e >> 2, c8 = e & 3, i = i0 + r, j = j0 + c8 * 8;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (i < t && j < tp) val = *(const uint4*)(wh + (size_t)i * tp + j);
            *(uint4*)(Ws + r * TA_WS + c8 * 8) = val;
        }
        for (unsigned e = tid; e < 32 * 64; e += 128) {
            unsigned kk = e >> 6, n = e & 63, j = j0 + kk;
            __half x = __float2half(0.0f);
            if (j < t && n < ncols) x = v[(size_t)j * vs + voff + h * dv + n0 + n];
            Vs[n * TA_WS + kk] = x;
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const __half* ap = Ws + (warp * 16 + g) * TA_WS + ks + 2 * q;
            unsigned a0 = *(const unsigned*)ap, a1 = *(const unsigned*)(ap + 8 * TA_WS);
            unsigned a2 = *(const unsigned*)(ap + 8), a3 = *(const unsigned*)(ap + 8 * TA_WS + 8);
            #pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                if (nt * 8 < (int)ncols) {
                    const __half* bp = Vs + (nt * 8 + g) * TA_WS + ks + 2 * q;
                    unsigned b0 = *(const unsigned*)bp, b1 = *(const unsigned*)(bp + 8);
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            unsigned i = i0 + warp * 16 + g + (e >> 1) * 8, c = nt * 8 + 2 * q + (e & 1);
            if (i < t && c < ncols) {
                float o = acc[nt][e];
                if (has_mult) o *= mult[(size_t)i * mstride + h * dv + n0 + c];
                out[(size_t)i * (H * dv) + h * dv + n0 + c] = __float2half(o);
            }
        }
    }
}

// The nonlinear attention's values: z = [a | b | gate] rows of 3 * hid; xs = b * tanh(a).
extern "C" __global__ void ta_nl_prep(const float* z, __half* xs, unsigned t, unsigned hid) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= t * hid) return;
    unsigned i = g / hid, c = g % hid;
    const float* r = z + (size_t)i * 3 * hid;
    xs[g] = __float2half(r[hid + c] * tanhf(r[c]));
}

// The convolution module's gate: g = z[:d] * sigmoid(z[d:]).
extern "C" __global__ void ta_glu(const float* z, float* g, unsigned t, unsigned d) {
    unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= t * d) return;
    unsigned i = e / d, c = e % d;
    g[e] = z[(size_t)i * 2 * d + c] * ta_sigmoid(z[(size_t)i * 2 * d + d + c]);
}

// The depthwise part of a convolution module: the causal convolution of the gated rows plus the chunkwise one
// (centred, zero outside, scaled at the edges), then Swoosh-R, as f16. A block a row, a thread a channel.
extern "C" __global__ void ta_dwconv(const float* g, const float* cw, const float* cb, const float* kw, const float* kb,
    const float* scale, __half* out, unsigned t, unsigned d, unsigned k) {
    unsigned i = blockIdx.x;
    const unsigned lp = k / 2, half = lp + 1;
    for (unsigned c = threadIdx.x; c < d; c += blockDim.x) {
        float a = cb[c];
        for (unsigned u = 0; u < half; u++) {
            int r = (int)i + (int)u - (int)lp;
            if (r >= 0) a += cw[u * d + c] * g[(size_t)r * d + c];
        }
        float b = kb[c];
        unsigned u0 = i < lp ? lp - i : 0, u1 = min(k, t + lp - i);
        for (unsigned u = u0; u < u1; u++) b += kw[u * d + c] * g[(size_t)(i + u - lp) * d + c];
        int l = -1, rr = -1;
        if (t < k) { l = (int)i; rr = (int)(k - t + i); }
        else { if (i < k) l = (int)i; if (i >= t - k) rr = (int)(i - (t - k)); }
        float f = 1.0f;
        if (l >= 0) f += scale[(size_t)l * d + c];
        if (rr >= 0) f += scale[((size_t)k + rr) * d + c];
        a += b * f;
        out[(size_t)i * d + c] = __float2half(ta_swr(a));
    }
}

// ---------------------------------------------------------------------------------------
// layer glue
// ---------------------------------------------------------------------------------------
// x = orig + (x - orig) * scale, per channel; refreshes the f16 copy.
extern "C" __global__ void ta_bypass(const float* orig, float* x, const float* scale, __half* xh, unsigned t, unsigned d) {
    unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= t * d) return;
    float o = orig[e];
    float v = o + (x[e] - o) * scale[e % d];
    x[e] = v;
    xh[e] = __float2half(v);
}

// The layer's end: BiasNorm of x, then the bypass with the layer's input. f32 and f16 out.
extern "C" __global__ void __launch_bounds__(256) ta_norm_bypass(const float* x, const float* orig, const float* nb,
    const float* bp, float* out, __half* outh, unsigned d, float nscale) {
    __shared__ float part[32];
    size_t base = (size_t)blockIdx.x * d;
    float s = 0.0f;
    for (unsigned c = threadIdx.x; c < d; c += blockDim.x) { float v = x[base + c] - nb[c]; s += v * v; }
    s = ta_block_sum(s, part);
    float f = nscale / sqrtf(s / (float)d);
    for (unsigned c = threadIdx.x; c < d; c += blockDim.x) {
        float o = orig[base + c];
        float v = o + (x[base + c] * f - o) * bp[c];
        out[base + c] = v;
        outh[base + c] = __float2half(v);
    }
}

// SimpleDownsample: y[i] = sum_k w[k] * x[min(i * ds + k, t - 1)]. `yh` (f16 copy) only when want_h.
extern "C" __global__ void ta_down(const float* x, const float* w, float* y, __half* yh, unsigned t, unsigned d,
    unsigned ds, unsigned dt, unsigned want_h) {
    unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= dt * d) return;
    unsigned i = e / d, c = e % d;
    float a = 0.0f;
    for (unsigned k = 0; k < ds; k++) a += w[k] * x[(size_t)min(i * ds + k, t - 1) * d + c];
    y[e] = a;
    if (want_h) yh[e] = __float2half(a);
}

// out[i] = orig[i] + (y[i / ds] - orig[i]) * combine.
extern "C" __global__ void ta_up_combine(const float* orig, const float* y, const float* comb, float* out,
    unsigned t, unsigned d, unsigned ds) {
    unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= t * d) return;
    unsigned i = e / d, c = e % d;
    float o = orig[e];
    out[e] = o + (y[(size_t)(i / ds) * d + c] - o) * comb[c];
}

// A stack of another width: the first min(ds, dd) channels kept, the rest zero.
extern "C" __global__ void ta_convert_dim(const float* src, float* dst, __half* dsth, unsigned t, unsigned ds, unsigned dd) {
    unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= t * dd) return;
    unsigned i = e / dd, c = e % dd;
    float v = c < ds ? src[(size_t)i * ds + c] : 0.0f;
    dst[e] = v;
    dsth[e] = __float2half(v);
}

// dst[i, off + c - a] = src[i, c] for c in [a, b).
extern "C" __global__ void ta_copy_cols(const float* src, float* dst, unsigned rows, unsigned sd, unsigned a, unsigned b,
    unsigned dd, unsigned off) {
    unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned wdt = b - a;
    if (e >= rows * wdt) return;
    unsigned i = e / wdt, c = e % wdt;
    dst[(size_t)i * dd + off + c] = src[(size_t)i * sd + a + c];
}
"#;
