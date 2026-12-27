//! Kernels of the Kokoro text-to-speech runner (`crate::tts`), compiled from one source.
//!
//! Convention as everywhere in this crate: buffers first, then `int` / `float` constants
//! (floats cross as `f32::to_bits()`). Tensors are f32. Convolution tensors are
//! channel-major `[channel][time]`; token tensors are `[token][feature]`.

pub const SRC: &str = r#"
#define PI_F 3.14159265358979f

__device__ __forceinline__ float tts_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ float tts_block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) r += red[i];
    return r;
}

// C[m][n] = sum_k A[m*sam + k*sak] * B[k*sbk + n*sbn], with the activation `leaky(bslope)` applied to
// every B element, then a bias per row (mode 1) or per column (mode 2), then `act` (1: tanh GELU).
// C is written at m * ldc + n.
extern "C" __global__ void tts_gemm(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                                    const float* __restrict__ bias, int M, int N, int K, int sam, int sak, int sbk,
                                    int sbn, int ldc, int bias_mode, int act, float bslope) {
    __shared__ float As[8][65];
    __shared__ float Bs[8][65];
    int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int bm = blockIdx.y * 64, bn = blockIdx.x * 64;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 8) {
        for (int e = tid; e < 512; e += 256) {
            int m, kk;
            if (sak == 1) { m = e >> 3; kk = e & 7; } else { kk = e >> 6; m = e & 63; }
            int gm = bm + m, gk = k0 + kk;
            As[kk][m] = (gm < M && gk < K) ? A[(long long)gm * sam + (long long)gk * sak] : 0.f;
            int n, kb;
            if (sbk == 1) { n = e >> 3; kb = e & 7; } else { kb = e >> 6; n = e & 63; }
            int gn = bn + n, gkb = k0 + kb;
            float v = (gn < N && gkb < K) ? B[(long long)gkb * sbk + (long long)gn * sbn] : 0.f;
            if (v < 0.f) v *= bslope;
            Bs[kb][n] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) a[i] = As[kk][ty + 16 * i];
            #pragma unroll
            for (int j = 0; j < 4; j++) b[j] = Bs[kk][tx + 16 * j];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int m = bm + ty + 16 * i, n = bn + tx + 16 * j;
            if (m < M && n < N) {
                float v = acc[i][j];
                if (bias_mode == 1) v += bias[m];
                else if (bias_mode == 2) v += bias[n];
                if (act == 1) v = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
                C[(long long)m * ldc + n] = v;
            }
        }
}

__device__ __forceinline__ unsigned tts_pk(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ float tts_h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// `tts_gemm` on the tensor cores (f16 operands, f32 sums), with a batch index in blockIdx.z that
// advances A, B and C by bsa, bsb, bsc elements. With `split` every operand is carried as a high and
// a low f16 part and the product takes three passes, which keeps about 20 bits of each factor.
extern "C" __global__ void __launch_bounds__(128) tts_gemm_mma(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                                    const float* __restrict__ bias, int M, int N, int K, int sam, int sak, int sbk,
                                    int sbn, int ldc, int bias_mode, int act, float bslope, int bsa, int bsb, int bsc, int split) {
    __shared__ __align__(16) unsigned short As[64][40];
    __shared__ __align__(16) unsigned short Bs[64][40];
    __shared__ __align__(16) unsigned short Al[64][40];
    __shared__ __align__(16) unsigned short Bl[64][40];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int wm = (warp & 1) * 32, wn = (warp >> 1) * 32;
    int g = lane >> 2, tq = lane & 3;
    int bm = blockIdx.y * 64, bn = blockIdx.x * 64;
    A += (long long)blockIdx.z * bsa; B += (long long)blockIdx.z * bsb; C += (long long)blockIdx.z * bsc;
    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int r = 0; r < 16; r++) {
            int e = tid + r * 128;
            int m, kk, n, kb;
            if (sak == 1) { kk = e & 31; m = e >> 5; } else { m = e & 63; kk = e >> 6; }
            if (sbk == 1) { kb = e & 31; n = e >> 5; } else { n = e & 63; kb = e >> 6; }
            int gm = bm + m, gk = k0 + kk;
            float a = (gm < M && gk < K) ? A[(long long)gm * sam + (long long)gk * sak] : 0.f;
            unsigned short ah = (unsigned short)(tts_pk(a, 0.f) & 0xffffu);
            As[m][kk] = ah;
            if (split) Al[m][kk] = (unsigned short)(tts_pk(a - tts_h2f(ah), 0.f) & 0xffffu);
            int gn = bn + n, gkb = k0 + kb;
            float v = (gn < N && gkb < K) ? B[(long long)gkb * sbk + (long long)gn * sbn] : 0.f;
            if (v < 0.f) v *= bslope;
            unsigned short vh = (unsigned short)(tts_pk(v, 0.f) & 0xffffu);
            Bs[n][kb] = vh;
            if (split) Bl[n][kb] = (unsigned short)(tts_pk(v - tts_h2f(vh), 0.f) & 0xffffu);
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            unsigned af[2][4], bf[4][2];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                const unsigned short* ap = &As[wm + i * 16 + g][ks + 2 * tq];
                af[i][0] = *(const unsigned*)(ap);
                af[i][1] = *(const unsigned*)(ap + 8 * 40);
                af[i][2] = *(const unsigned*)(ap + 8);
                af[i][3] = *(const unsigned*)(ap + 8 * 40 + 8);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const unsigned short* bp = &Bs[wn + j * 8 + g][ks + 2 * tq];
                bf[j][0] = *(const unsigned*)(bp);
                bf[j][1] = *(const unsigned*)(bp + 8);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
                        : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), "r"(bf[j][0]), "r"(bf[j][1]));
            if (split) {
                unsigned al[2][4], bl[4][2];
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    const unsigned short* ap = &Al[wm + i * 16 + g][ks + 2 * tq];
                    al[i][0] = *(const unsigned*)(ap);
                    al[i][1] = *(const unsigned*)(ap + 8 * 40);
                    al[i][2] = *(const unsigned*)(ap + 8);
                    al[i][3] = *(const unsigned*)(ap + 8 * 40 + 8);
                }
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const unsigned short* bp = &Bl[wn + j * 8 + g][ks + 2 * tq];
                    bl[j][0] = *(const unsigned*)(bp);
                    bl[j][1] = *(const unsigned*)(bp + 8);
                }
                #pragma unroll
                for (int i = 0; i < 2; i++)
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
                            : "r"(al[i][0]), "r"(al[i][1]), "r"(al[i][2]), "r"(al[i][3]), "r"(bf[j][0]), "r"(bf[j][1]));
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
                            : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), "r"(bl[j][0]), "r"(bl[j][1]));
                    }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int m = bm + wm + i * 16 + g + (e >> 1) * 8, n = bn + wn + j * 8 + 2 * tq + (e & 1);
                if (m < M && n < N) {
                    float v = acc[i][j][e];
                    if (bias_mode == 1) v += bias[m];
                    else if (bias_mode == 2) v += bias[n];
                    if (act == 1) v = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
                    C[(long long)m * ldc + n] = v;
                }
            }
}

// In-place softmax of `rows` rows of `n` scores each (row stride n), scaled by `scale`.
extern "C" __global__ void tts_softmax(float* __restrict__ s, int n, float scale) {
    __shared__ float red[32];
    float* r = s + (long long)blockIdx.x * n;
    float mx = -3.0e38f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, r[j] * scale);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); w++) mx = fmaxf(mx, red[w]);
    float z = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) { float e = expf(r[j] * scale - mx); r[j] = e; z += e; }
    float zs = tts_block_sum(z, red);
    float inv = 1.0f / zs;
    for (int j = threadIdx.x; j < n; j += blockDim.x) r[j] *= inv;
}

// 1-D convolution as an implicit GEMM. w is [cout][cin*kw]. The input element is first mapped by
// flags&4: v*sc[ci]+sh[ci]; then act 1: leaky(slope), act 2: Snake with alpha[ci]; positions outside
// the signal stay zero (padding comes after the activation). The result is
//   oscale * (acc + bias[co] + R[co*rld + t/rdiv]) (+ out) .
// flags: 1 bias, 2 R, 4 affine, 16 accumulate into out.
extern "C" __global__ void tts_conv(const float* __restrict__ x, const float* __restrict__ w, float* out,
                                    const float* __restrict__ bias, const float* __restrict__ R,
                                    const float* __restrict__ sc, const float* __restrict__ sh,
                                    const float* __restrict__ alpha, int cin, int cout, int kw, int stride,
                                    int pad, int dil, int tin, int tout, int xld, int ldc, int rld, int rdiv,
                                    int flags, int act, float slope, float oscale) {
    __shared__ float As[8][65];
    __shared__ float Bs[8][65];
    int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int bm = blockIdx.y * 64, bn = blockIdx.x * 64;
    int K = cin * kw;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 8) {
        for (int e = tid; e < 512; e += 256) {
            int kk = e & 7, m = e >> 3;
            int gm = bm + m, gk = k0 + kk;
            As[kk][m] = (gm < cout && gk < K) ? w[(long long)gm * K + gk] : 0.f;
            int n = e & 63, kb = e >> 6;
            int gn = bn + n, gkb = k0 + kb;
            float v = 0.f;
            if (gn < tout && gkb < K) {
                int ci = gkb / kw, tap = gkb - ci * kw;
                int ti = gn * stride + tap * dil - pad;
                if (ti >= 0 && ti < tin) {
                    v = x[(long long)ci * xld + ti];
                    if (flags & 4) v = v * sc[ci] + sh[ci];
                    if (act == 1) { if (v < 0.f) v *= slope; }
                    else if (act == 2) { float a = alpha[ci]; float s = sinf(a * v); v += s * s / a; }
                }
            }
            Bs[kb][n] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) a[i] = As[kk][ty + 16 * i];
            #pragma unroll
            for (int j = 0; j < 4; j++) b[j] = Bs[kk][tx + 16 * j];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int m = bm + ty + 16 * i, n = bn + tx + 16 * j;
            if (m < cout && n < tout) {
                float v = acc[i][j];
                if (flags & 1) v += bias[m];
                if (flags & 2) v += R[(long long)m * rld + n / rdiv];
                v *= oscale;
                long long o = (long long)m * ldc + n;
                if (flags & 16) v += out[o];
                out[o] = v;
            }
        }
}

// The input of a tensor-core convolution: x [c][t] through the affine map and activation of
// `tts_conv`, rounded to f16.
extern "C" __global__ void tts_prep(const float* __restrict__ x, const float* __restrict__ sc,
                                    const float* __restrict__ sh, const float* __restrict__ alpha,
                                    unsigned short* out, int C, int T, int affine, int act, float slope) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)C * T) return;
    int c = (int)(i / T);
    float v = x[i];
    if (affine) v = v * sc[c] + sh[c];
    if (act == 1) { if (v < 0.f) v *= slope; }
    else if (act == 2) { float al = alpha[c]; float s = sinf(al * v); v += s * s / al; }
    out[i] = (unsigned short)(tts_pk(v, 0.f) & 0xffffu);
}

// A convolution as one product: M = output rows (time), N = output channels, K = taps x channels, the
// input channel-last f16 with a zero border (`tts_prep_t`), the weights `[cout][kpad]` f16 with the taps
// outermost. The main loop is the `cnn_cv` tile's: BM x BN over (BM/32) x (BN/64) warps of m16n8k16 steps,
// ST stages of 16-byte cp.async into rows of 64 bytes swizzled by chunk ^ ((row >> 1) & 3), ldmatrix, the
// next k16 step's fragments loaded before this one's products, f32 sums. The epilogue goes through shared
// memory so that the f32 output `out [cout][M]` is written in rows (bias, residual `R [n][m / rdiv]`, scale,
// accumulate into out), and, when asked, the per-channel sums of the values and of their squares go to
// `stats` (two f64 per channel) for the normalisation that follows.
template <int BM, int BN, int ST, bool MT, bool H, bool SPLIT>
__device__ __forceinline__ void tts_cv_impl(const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
    float* __restrict__ out, const float* __restrict__ bias,
    const float* __restrict__ R, double* __restrict__ stats, int xstride, int dtap, int M, int N, int K, int kpad, int cin,
    int ldc, int rld, int rdiv, int flags, float oscale, int splits) {
    constexpr int WM = BM / 32, WN = BN / 64, TH = 32 * WM * WN, MI = 2, NI = 8, BK = 32;
    constexpr int AS = BM * 64, BS = BN * 64, IA = BM * 4 / TH, IB = BN * 4 / TH, RS = TH / 4;
    static_assert(IA >= 1 && IB >= 1, "copies per thread");
    extern __shared__ __align__(128) unsigned char smem_t[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem_t);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp % WM, wn = warp / WM;
    const bool nfirst = M > N && (M + BM - 1) / BM <= 65535;
    const int m0 = (nfirst ? blockIdx.y : blockIdx.x) * BM, n0 = (nfirst ? blockIdx.x : blockIdx.y) * BN;
    const int ch = tid & 3, rr = tid >> 2;
    const int nkall = (K + BK - 1) / BK;
    const int kb = SPLIT ? (int)(((long long)blockIdx.z * nkall) / splits) : 0;
    const int nk = SPLIT ? (int)(((long long)(blockIdx.z + 1) * nkall) / splits) - kb : nkall;
    const unsigned short* asrc[IA]; bool aval[IA]; unsigned adst[IA];
    #pragma unroll
    for (int it = 0; it < IA; it++) {
        int r = rr + it * RS, m = m0 + r;
        aval[it] = m < M;
        long long ro = !aval[it] ? 0 : MT ? (long long)m * xstride : (long long)m * cin;
        asrc[it] = x + ro;
        adst[it] = sbase + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4);
    }
    const unsigned short* bsrc[IB]; int bbytes[IB]; unsigned bdst[IB];
    #pragma unroll
    for (int it = 0; it < IB; it++) {
        int r = rr + it * RS, n = n0 + r;
        bbytes[it] = n < N ? 16 : 0;
        bsrc[it] = w + (long long)(n < N ? n : 0) * kpad + ch * 8;
        bdst[it] = sbase + ST * AS + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4);
    }
    // this thread's 8 channels of the K range: tap and channel, advanced by the 32 of a step
    int ktap = MT ? (kb * BK + ch * 8) / cin : 0, krem = MT ? (kb * BK + ch * 8) - ktap * cin : ch * 8;
    #define CV_LOAD(stage, k0) do { \
        int kk = (k0) + ch * 8, koff = kk, abytes = kk < K ? 16 : 0; \
        if (MT) { koff = ktap * dtap + krem; krem += BK; while (krem >= cin) { krem -= cin; ktap++; } } \
        _Pragma("unroll") \
        for (int it = 0; it < IA; it++) \
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(adst[it] + (stage) * AS), "l"(asrc[it] + koff), "r"(aval[it] ? abytes : 0)); \
        _Pragma("unroll") \
        for (int it = 0; it < IB; it++) \
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bdst[it] + (stage) * BS), "l"(bsrc[it] + (k0)), "r"(bbytes[it])); \
        asm volatile("cp.async.commit_group;\n" ::); \
    } while (0)
    float acc[MI][NI][4];
    unsigned hac[MI][NI][2];
    #pragma unroll
    for (int a = 0; a < MI; a++)
        #pragma unroll
        for (int b = 0; b < NI; b++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
            hac[a][b][0] = 0u; hac[a][b][1] = 0u;
        }
    #pragma unroll
    for (int s = 0; s < ST - 1; s++) { if (s < nk) { CV_LOAD(s, (kb + s) * BK); } else { asm volatile("cp.async.commit_group;\n" ::); } }
    const int xa = ((lane & 15) >> 1) & 3, xb = ((lane & 7) >> 1) & 3;
    unsigned aaddr[2], baddr[2];
    #pragma unroll
    for (int q = 0; q < 2; q++) {
        aaddr[q] = sbase + (wm * 32 + (lane & 15)) * 64 + (((2 * q + (lane >> 4)) ^ xa) << 4);
        baddr[q] = sbase + ST * AS + (wn * 64 + (lane >> 4) * 8 + (lane & 7)) * 64 + (((2 * q + ((lane >> 3) & 1)) ^ xb) << 4);
    }
    unsigned fa[2][MI][4], fb[2][NI][2];
    #define CV_FRAGS(buf, stage, q) do { \
        _Pragma("unroll") \
        for (int mi = 0; mi < MI; mi++) \
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" \
                : "=r"(fa[buf][mi][0]), "=r"(fa[buf][mi][1]), "=r"(fa[buf][mi][2]), "=r"(fa[buf][mi][3]) : "r"(aaddr[q] + (stage) * AS + mi * 16 * 64)); \
        _Pragma("unroll") \
        for (int ni = 0; ni < NI; ni += 2) \
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" \
                : "=r"(fb[buf][ni][0]), "=r"(fb[buf][ni][1]), "=r"(fb[buf][ni + 1][0]), "=r"(fb[buf][ni + 1][1]) : "r"(baddr[q] + (stage) * BS + ni * 8 * 64)); \
    } while (0)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2));
    __syncthreads();
    CV_FRAGS(0, 0, 0);
    int cur = 0;
    #pragma unroll 2
    for (int kt = 0; kt < nk; ++kt) {
        #pragma unroll
        for (int q = 0; q < 2; q++) {
            if (q == 0) {
                int nx = kt + ST - 1;
                if (nx < nk) { CV_LOAD(cur == 0 ? ST - 1 : cur - 1, (kb + nx) * BK); } else { asm volatile("cp.async.commit_group;\n" ::); }
                CV_FRAGS(1, cur, 1);
            } else if (kt + 1 < nk) {
                asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2));
                __syncthreads();
                CV_FRAGS(0, cur + 1 == ST ? 0 : cur + 1, 0);
            }
            #pragma unroll
            for (int mi = 0; mi < MI; mi++)
                #pragma unroll
                for (int ni = 0; ni < NI; ni++) {
                    if (H) {
                        asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                            : "+r"(hac[mi][ni][0]), "+r"(hac[mi][ni][1])
                            : "r"(fa[q][mi][0]), "r"(fa[q][mi][1]), "r"(fa[q][mi][2]), "r"(fa[q][mi][3]), "r"(fb[q][ni][0]), "r"(fb[q][ni][1]));
                    } else {
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                            : "r"(fa[q][mi][0]), "r"(fa[q][mi][1]), "r"(fa[q][mi][2]), "r"(fa[q][mi][3]), "r"(fb[q][ni][0]), "r"(fb[q][ni][1]));
                    }
                }
        }
        cur = cur + 1 == ST ? 0 : cur + 1;
        if (H && ((kt & 3) == 3 || kt + 1 == nk)) {
            // the sums of up to 128 inputs, in f16, join the f32 sums
            #pragma unroll
            for (int mi = 0; mi < MI; mi++)
                #pragma unroll
                for (int ni = 0; ni < NI; ni++)
                    #pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        acc[mi][ni][hh * 2] += tts_h2f((unsigned short)(hac[mi][ni][hh] & 0xffffu));
                        acc[mi][ni][hh * 2 + 1] += tts_h2f((unsigned short)(hac[mi][ni][hh] >> 16));
                        hac[mi][ni][hh] = 0u;
                    }
        }
    }
    #undef CV_LOAD
    #undef CV_FRAGS
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    if (SPLIT) {
        // the f32 sums of this block's range of K: part[z][m][n]
        float* part = out + (long long)blockIdx.z * M * N;
        const int Rr0 = lane >> 2, Q0 = lane & 3;
        #pragma unroll
        for (int mi = 0; mi < MI; mi++)
            #pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const int mm = m0 + wm * 32 + mi * 16 + hh * 8 + Rr0;
                if (mm >= M) continue;
                #pragma unroll
                for (int ni = 0; ni < NI; ni++) {
                    const int nn = n0 + wn * 64 + ni * 8 + 2 * Q0;
                    if (nn >= N) continue;
                    if (nn + 1 < N) *(float2*)(part + (long long)mm * N + nn) = make_float2(acc[mi][ni][hh * 2], acc[mi][ni][hh * 2 + 1]);
                    else part[(long long)mm * N + nn] = acc[mi][ni][hh * 2];
                }
            }
        return;
    }
    constexpr int EP = BM + 4;
    float* et = (float*)smem_t;
    const int Rr = lane >> 2, Q = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < MI; mi++)
        #pragma unroll
        for (int hh = 0; hh < 2; hh++)
            #pragma unroll
            for (int ni = 0; ni < NI; ni++)
                #pragma unroll
                for (int e = 0; e < 2; e++)
                    et[(wn * 64 + ni * 8 + 2 * Q + e) * EP + wm * 32 + mi * 16 + hh * 8 + Rr] = acc[mi][ni][hh * 2 + e];
    __syncthreads();
    if (flags & 64) {
        // a matrix product: out[m][n] row-major, with bias and the tanh GELU (flag 128)
        constexpr int NG = BN / 4;
        for (int idx = tid; idx < BM * NG; idx += TH) {
            const int lm = idx % BM, ng = idx / BM, mm = m0 + lm, nn = n0 + ng * 4;
            if (mm >= M || nn >= N) continue;
            float vv[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float t = et[(ng * 4 + j) * EP + lm];
                if (nn + j < N) {
                    if (flags & 1) t += bias[nn + j];
                    if (flags & 128) t = 0.5f * t * (1.0f + tanhf(0.7978845608f * (t + 0.044715f * t * t * t)));
                }
                vv[j] = t;
            }
            float* o = out + (long long)mm * ldc + nn;
            if (nn + 3 < N && (ldc & 3) == 0) *(float4*)o = make_float4(vv[0], vv[1], vv[2], vv[3]);
            else
                #pragma unroll
                for (int j = 0; j < 4; j++) if (nn + j < N) o[j] = vv[j];
        }
        return;
    }
    constexpr int CPR = BM / 4, RP = TH / CPR;
    const int ml = (tid % CPR) * 4, m = m0 + ml;
    const bool vec = (ldc & 3) == 0 && m + 3 < M;
    for (int r = tid / CPR; r < BN; r += RP) {
        const int n = n0 + r;
        float4 v = *(const float4*)(et + r * EP + ml);
        float vv[4] = {v.x, v.y, v.z, v.w};
        float s1 = 0.f, s2 = 0.f;
        if (n < N) {
            const float b = (flags & 1) ? bias[n] : 0.f;
            long long o = (long long)n * ldc + m;
            float rv[4] = {0.f, 0.f, 0.f, 0.f}, ov[4] = {0.f, 0.f, 0.f, 0.f};
            if (flags & 2) {
                const float* rp = R + (long long)n * rld;
                if (vec && rdiv == 1 && (rld & 3) == 0) { float4 q = *(const float4*)(rp + m); rv[0] = q.x; rv[1] = q.y; rv[2] = q.z; rv[3] = q.w; }
                else if (vec && rdiv == 2 && (rld & 1) == 0) { float2 q = *(const float2*)(rp + (m >> 1)); rv[0] = q.x; rv[1] = q.x; rv[2] = q.y; rv[3] = q.y; }
                else
                    #pragma unroll
                    for (int j = 0; j < 4; j++) if (m + j < M) rv[j] = rp[(m + j) / rdiv];
            }
            if (flags & 16) {
                if (vec) { float4 q = *(const float4*)(out + o); ov[0] = q.x; ov[1] = q.y; ov[2] = q.z; ov[3] = q.w; }
                else
                    #pragma unroll
                    for (int j = 0; j < 4; j++) if (m + j < M) ov[j] = out[o + j];
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (m + j < M) {
                    float t = (vv[j] + b + rv[j]) * oscale;
                    s1 += t; s2 += t * t;
                    vv[j] = t + ov[j];
                }
            }
            if (vec) *(float4*)(out + o) = make_float4(vv[0], vv[1], vv[2], vv[3]);
            else
                #pragma unroll
                for (int j = 0; j < 4; j++) if (m + j < M) out[o + j] = vv[j];
        }
        if (flags & 32) {
            #pragma unroll
            for (int d = CPR / 2; d > 0; d >>= 1) { s1 += __shfl_xor_sync(0xffffffffu, s1, d); s2 += __shfl_xor_sync(0xffffffffu, s2, d); }
            if ((tid % CPR) == 0 && n < N) { atomicAdd(stats + n, (double)s1); atomicAdd(stats + N + n, (double)s2); }
        }
    }
}
#define TTS_CV_ENTRY(BM, BN, ST, H, SP, NAME) \
extern "C" __global__ void __launch_bounds__((BM / 32) * (BN / 64) * 32, 1) NAME(const unsigned short* x, const unsigned short* w, \
    float* out, const float* bias, const float* R, double* stats, int xstride, int dtap, int M, int N, int K, int kpad, \
    int cin, int ntaps, int ldc, int rld, int rdiv, int flags, float oscale, int splits) { \
    if (ntaps == 1) tts_cv_impl<BM, BN, ST, false, H, SP>(x, w, out, bias, R, stats, xstride, dtap, M, N, K, kpad, cin, ldc, rld, rdiv, flags, oscale, splits); \
    else tts_cv_impl<BM, BN, ST, true, H, SP>(x, w, out, bias, R, stats, xstride, dtap, M, N, K, kpad, cin, ldc, rld, rdiv, flags, oscale, splits); \
}
TTS_CV_ENTRY(64, 64, 4, false, false, tts_cv64x64s4)
TTS_CV_ENTRY(64, 128, 3, false, false, tts_cv64x128s3)
TTS_CV_ENTRY(128, 64, 3, false, false, tts_cv128x64s3)
TTS_CV_ENTRY(128, 128, 3, false, false, tts_cv128x128s3)
TTS_CV_ENTRY(64, 64, 4, true, false, tts_cv64x64s4h)
TTS_CV_ENTRY(64, 128, 3, true, false, tts_cv64x128s3h)
TTS_CV_ENTRY(128, 64, 3, true, false, tts_cv128x64s3h)
TTS_CV_ENTRY(128, 128, 3, true, false, tts_cv128x128s3h)
TTS_CV_ENTRY(64, 64, 4, false, true, tts_cv64x64s4p)
TTS_CV_ENTRY(64, 128, 3, false, true, tts_cv64x128s3p)
TTS_CV_ENTRY(128, 64, 3, false, true, tts_cv128x64s3p)
TTS_CV_ENTRY(128, 128, 3, false, true, tts_cv128x128s3p)

// Per-channel scale and shift of an instance norm from the sums of a convolution's epilogue: `sums` holds C
// sums then C sums of squares (f64) over T values, `fc[goff + c]`, `fc[goff + C + c]` the style's gamma and beta.
extern "C" __global__ void tts_stats_fin(const double* __restrict__ sums, const float* __restrict__ fc, float* scsh,
                                         int C, int T, int goff) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    double mean = sums[c] / T;
    double var = fmax(sums[C + c] / T - mean * mean, 0.0);
    float g = (1.0f + fc[goff + c]) * (float)rsqrt(var + 1e-5);
    scsh[c] = g;
    scsh[C + c] = fc[goff + C + c] - (float)mean * g;
}

// x f32 [t][k] as the f16 operand of a product carried at about 20 bits: xh [t][3k] = [hi | lo | hi] where
// hi = f16(x) and lo = f16(x - hi); against the weights' [hi | hi | lo] the sum over 3k gives
// hi*hi + lo*hi + hi*lo of every pair, in f32 sums.
extern "C" __global__ void tts_split3(const float* __restrict__ x, unsigned short* xh, int rows, int k) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * k) return;
    int r = (int)(i / k), c = (int)(i - (long long)r * k);
    float v = x[i];
    unsigned short hi = (unsigned short)(tts_pk(v, 0.f) & 0xffffu);
    unsigned short lo = (unsigned short)(tts_pk(v - tts_h2f(hi), 0.f) & 0xffffu);
    unsigned short* o = xh + (long long)r * 3 * k + c;
    o[0] = hi; o[k] = lo; o[2 * k] = hi;
}

// The parts of a split K of a matrix product (part [z][m][n]) added, plus bias and the tanh GELU (act 1).
extern "C" __global__ void tts_dense_fin(const float* __restrict__ part, const float* __restrict__ bias, float* out,
                                         int M, int N, int splits, int ldc, int flags) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)M * N) return;
    int m = (int)(i / N), n = (int)(i - (long long)m * N);
    float v = 0.f;
    for (int z = 0; z < splits; z++) v += part[(long long)z * M * N + i];
    if (flags & 1) v += bias[n];
    if (flags & 128) v = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    out[(long long)m * ldc + n] = v;
}

// The input of an `tts_cv` convolution: x [c][t] through the affine map and activation of `tts_conv`,
// rounded to f16 and written channel-last, xh[(pad + t) * cp + c], with `pad` rows of zeros on either side
// and zeros for the channels from `C` to `cp`. Blocks: 64 channels x 32 rows of the padded volume.
extern "C" __global__ void __launch_bounds__(256) tts_prep_t(const float* __restrict__ x, const float* __restrict__ sc,
                                    const float* __restrict__ sh, const float* __restrict__ alpha,
                                    unsigned short* xh, int C, int T, int cp, int pad, int affine, int act, float slope) {
    __shared__ float tile[64][65];   // [row][channel]
    int c0 = blockIdx.x * 64, r0 = blockIdx.y * 64;
    int tid = threadIdx.x;
    // read: a warp takes one channel, 32 lanes x 4 rows (float4 where the row is aligned)
    int lane = tid & 31, w = tid >> 5;
    for (int i = w; i < 64; i += 8) {
        int c = c0 + i;
        int t = r0 + lane * 2 - pad;
        float v0 = 0.f, v1 = 0.f;
        if (c < C) {
            const float* rowp = x + (long long)c * T;
            float s = 1.f, b = 0.f, al = 1.f;
            if (affine) { s = sc[c]; b = sh[c]; }
            if (act == 2) al = alpha[c];
            if (t >= 0 && t < T) { v0 = rowp[t]; if (affine) v0 = v0 * s + b;
                if (act == 1) { if (v0 < 0.f) v0 *= slope; } else if (act == 2) { float q = sinf(al * v0); v0 += q * q / al; } }
            if (t + 1 >= 0 && t + 1 < T) { v1 = rowp[t + 1]; if (affine) v1 = v1 * s + b;
                if (act == 1) { if (v1 < 0.f) v1 *= slope; } else if (act == 2) { float q = sinf(al * v1); v1 += q * q / al; } }
        }
        tile[lane * 2][i] = v0;
        tile[lane * 2 + 1][i] = v1;
    }
    __syncthreads();
    // write: 8 channels (16 bytes) of one row per thread
    int cg = tid & 7, rw = tid >> 3;
    for (int j = rw; j < 64; j += 32) {
        int r = r0 + j, c = c0 + cg * 8;
        if (r < T + 2 * pad && c < cp) {
            uint4 o;
            o.x = tts_pk(tile[j][cg * 8], tile[j][cg * 8 + 1]);
            o.y = tts_pk(tile[j][cg * 8 + 2], tile[j][cg * 8 + 3]);
            o.z = tts_pk(tile[j][cg * 8 + 4], tile[j][cg * 8 + 5]);
            o.w = tts_pk(tile[j][cg * 8 + 6], tile[j][cg * 8 + 7]);
            *(uint4*)(xh + (long long)r * cp + c) = o;
        }
    }
}

// The sum over the parts of a split K (part [z][m][n], from the `cnn_cv` tiles) as the output of a
// convolution: out [n][m] with the epilogue of `tts_conv_mma`.
extern "C" __global__ void tts_cv_fin(const float* __restrict__ part, const float* __restrict__ bias, const float* __restrict__ R,
                                      float* out, int M, int N, int splits, int ldc, int rld, int rdiv, int flags, float oscale) {
    __shared__ float tile[32][33];
    int n0 = blockIdx.x * 32, m0 = blockIdx.y * 32;
    int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
    for (int i = ty; i < 32; i += 8) {
        int m = m0 + i, n = n0 + tx;
        float v = 0.f;
        if (m < M && n < N) for (int z = 0; z < splits; z++) v += part[((long long)z * M + m) * N + n];
        tile[i][tx] = v;
    }
    __syncthreads();
    for (int i = ty; i < 32; i += 8) {
        int n = n0 + i, m = m0 + tx;
        if (n < N && m < M) {
            float v = tile[tx][i];
            if (flags & 1) v += bias[n];
            if (flags & 2) v += R[(long long)n * rld + m / rdiv];
            v *= oscale;
            long long o = (long long)n * ldc + m;
            if (flags & 16) v += out[o];
            out[o] = v;
        }
    }
}

// `tts_conv` on the tensor cores: x is the f16 output of `tts_prep`, the weights are rounded to f16
// on their way into shared memory, the sums stay f32, the epilogue is `tts_conv`'s. One block of 4
// warps computes 64 x 64 outputs, each warp 32 x 32 with m16n8k16 steps over a K slab of 32.
extern "C" __global__ void __launch_bounds__(128) tts_conv_mma(const unsigned short* __restrict__ x, const float* __restrict__ w, float* out,
                                    const float* __restrict__ bias, const float* __restrict__ R,
                                    int cin, int cout, int kw, int stride,
                                    int pad, int dil, int tin, int tout, int ldc, int rld, int rdiv,
                                    int flags, float oscale) {
    __shared__ __align__(16) unsigned short As[64][40];
    __shared__ __align__(16) unsigned short Bs[64][40];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int wm = (warp & 1) * 32, wn = (warp >> 1) * 32;
    int g = lane >> 2, tq = lane & 3;
    int bm = blockIdx.y * 64, bn = blockIdx.x * 64;
    int K = cin * kw;
    unsigned long long magic = (0x100000000ull + kw - 1) / kw;
    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int r = 0; r < 16; r++) {
            int e = tid + r * 128;
            int kk = e & 31, m = e >> 5;
            int gm = bm + m, gk = k0 + kk;
            float a = (gm < cout && gk < K) ? w[(long long)gm * K + gk] : 0.f;
            As[m][kk] = (unsigned short)(tts_pk(a, 0.f) & 0xffffu);
            int n = e & 63, kb = e >> 6;
            int gn = bn + n, gkb = k0 + kb;
            unsigned short v = 0;
            if (gn < tout && gkb < K) {
                int ci = (int)(((unsigned long long)gkb * magic) >> 32), tap = gkb - ci * kw;
                int ti = gn * stride + tap * dil - pad;
                if (ti >= 0 && ti < tin) v = x[(long long)ci * tin + ti];
            }
            Bs[n][kb] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            unsigned af[2][4], bf[4][2];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                const unsigned short* ap = &As[wm + i * 16 + g][ks + 2 * tq];
                af[i][0] = *(const unsigned*)(ap);
                af[i][1] = *(const unsigned*)(ap + 8 * 40);
                af[i][2] = *(const unsigned*)(ap + 8);
                af[i][3] = *(const unsigned*)(ap + 8 * 40 + 8);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const unsigned short* bp = &Bs[wn + j * 8 + g][ks + 2 * tq];
                bf[j][0] = *(const unsigned*)(bp);
                bf[j][1] = *(const unsigned*)(bp + 8);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
                        : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), "r"(bf[j][0]), "r"(bf[j][1]));
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int m = bm + wm + i * 16 + g + (e >> 1) * 8, n = bn + wn + j * 8 + 2 * tq + (e & 1);
                if (m < cout && n < tout) {
                    float v = acc[i][j][e];
                    if (flags & 1) v += bias[m];
                    if (flags & 2) v += R[(long long)m * rld + n / rdiv];
                    v *= oscale;
                    long long o = (long long)m * ldc + n;
                    if (flags & 16) v += out[o];
                    out[o] = v;
                }
            }
}

// `tts_conv_mma` with a 128 x 64 tile, a per-block table of the input offsets, the weights ready as f16 rows of `kp` (a multiple of 32,
// zero padded), and the next slab's global loads in flight while the current one is multiplied.
extern "C" __global__ void __launch_bounds__(256) tts_conv_mma2(const unsigned short* __restrict__ x, const unsigned short* __restrict__ w, float* out,
                                    const float* __restrict__ bias, const float* __restrict__ R,
                                    int cin, int cout, int kw, int stride,
                                    int pad, int dil, int tin, int tout, int ldc, int rld, int rdiv,
                                    int flags, float oscale, int kp) {
    extern __shared__ int tab[];
    __shared__ __align__(16) unsigned short As[128][40];
    __shared__ __align__(16) unsigned short Bs[64][36];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int wm = (warp & 3) * 32, wn = (warp >> 2) * 32;
    int g = lane >> 2, tq = lane & 3;
    int bm = blockIdx.y * 128, bn = blockIdx.x * 64;
    int K = cin * kw;
    int* rowb = tab; int* tapo = tab + K;
    for (int q = threadIdx.x; q < K; q += blockDim.x) { int ci = q / kw; rowb[q] = ci * tin; tapo[q] = (q - ci * kw) * dil - pad; }
    __syncthreads();
    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
    uint4 ra[2];
    unsigned short rb[8];
    int an = tid & 63, akb = tid >> 6;
    #define TTS_LOAD(k0) { \
        _Pragma("unroll") for (int r = 0; r < 2; r++) { \
            int e = tid + r * 256; int m = e >> 2, q = e & 3; int gm = bm + m; \
            ra[r] = make_uint4(0, 0, 0, 0); \
            if (gm < cout) ra[r] = *(const uint4*)(w + (long long)gm * kp + (k0) + q * 8); } \
        _Pragma("unroll") for (int r = 0; r < 8; r++) { \
            int gn = bn + an, gkb = (k0) + akb + 4 * r; \
            unsigned short v = 0; \
            if (gn < tout && gkb < K) { \
                int ti = gn * stride + tapo[gkb]; \
                if (ti >= 0 && ti < tin) v = x[rowb[gkb] + ti]; } \
            rb[r] = v; } }
    TTS_LOAD(0)
    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            int e = tid + r * 256; int m = e >> 2, q = e & 3;
            *(uint4*)(&As[m][q * 8]) = ra[r];
        }
        #pragma unroll
        for (int r = 0; r < 8; r++) Bs[an][akb + 4 * r] = rb[r];
        __syncthreads();
        if (k0 + 32 < K) TTS_LOAD(k0 + 32)
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            unsigned af[2][4], bf[4][2];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                const unsigned short* ap = &As[wm + i * 16 + g][ks + 2 * tq];
                af[i][0] = *(const unsigned*)(ap);
                af[i][1] = *(const unsigned*)(ap + 8 * 40);
                af[i][2] = *(const unsigned*)(ap + 8);
                af[i][3] = *(const unsigned*)(ap + 8 * 40 + 8);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const unsigned short* bp = &Bs[wn + j * 8 + g][ks + 2 * tq];
                bf[j][0] = *(const unsigned*)(bp);
                bf[j][1] = *(const unsigned*)(bp + 8);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
                        : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), "r"(bf[j][0]), "r"(bf[j][1]));
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int m = bm + wm + i * 16 + g + (e >> 1) * 8, n = bn + wn + j * 8 + 2 * tq + (e & 1);
                if (m < cout && n < tout) {
                    float v = acc[i][j][e];
                    if (flags & 1) v += bias[m];
                    if (flags & 2) v += R[(long long)m * rld + n / rdiv];
                    v *= oscale;
                    long long o = (long long)m * ldc + n;
                    if (flags & 16) v += out[o];
                    out[o] = v;
                }
            }
}

// Instance-norm statistics of every channel of x [C][T] with the style's scale and shift folded in:
// sc[c] = (1+gamma) / sqrt(var+eps), sh[c] = beta - mean*sc[c]; gamma and beta are fc[goff+c], fc[goff+C+c].
extern "C" __global__ void tts_stats(const float* __restrict__ x, const float* __restrict__ fc, float* scsh,
                                     int C, int T, int xld, int goff) {
    __shared__ float red[32];
    int c = blockIdx.x;
    const float* r = x + (long long)c * xld;
    float s = 0.f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) s += r[t];
    float mean = tts_block_sum(s, red) / (float)T;
    float v = 0.f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) { float d = r[t] - mean; v += d * d; }
    float var = tts_block_sum(v, red) / (float)T;
    if (threadIdx.x == 0) {
        float rstd = rsqrtf(var + 1e-5f);
        float g = (1.0f + fc[goff + c]) * rstd;
        scsh[c] = g;
        scsh[C + c] = fc[goff + C + c] - mean * g;
    }
}

// `tts_stats` and the preparation of the following tensor-core convolution in one pass over each
// channel: after the scale and shift are known the channel's row is written again as f16 through
// them and the activation (act 1 leaky(slope), 2 Snake(alpha[c])). Sums are taken about the first
// element so one pass gives the variance.
extern "C" __global__ void __launch_bounds__(512) tts_stats_prep(const float* __restrict__ x, const float* __restrict__ fc, float* scsh,
                                     const float* __restrict__ alpha, unsigned short* xh,
                                     int C, int T, int xld, int goff, int act, float slope) {
    __shared__ float red[32];
    int c = blockIdx.x;
    const float* r = x + (long long)c * xld;
    float p0 = r[0];
    float s1 = 0.f, s2 = 0.f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) { float d = r[t] - p0; s1 += d; s2 += d * d; }
    s1 = tts_block_sum(s1, red);
    s2 = tts_block_sum(s2, red);
    float md = s1 / (float)T;
    float mean = p0 + md;
    float var = fmaxf(s2 / (float)T - md * md, 0.f);
    float rstd = rsqrtf(var + 1e-5f);
    float g = (1.0f + fc[goff + c]) * rstd;
    float sh = fc[goff + C + c] - mean * g;
    if (threadIdx.x == 0) { scsh[c] = g; scsh[C + c] = sh; }
    float al = act == 2 ? alpha[c] : 1.f;
    float ial = 1.0f / al;
    unsigned short* o = xh + (long long)c * T;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        float v = r[t] * g + sh;
        if (act == 1) { if (v < 0.f) v *= slope; }
        else if (act == 2) { float sn = sinf(al * v); v += sn * sn * ial; }
        o[t] = (unsigned short)(tts_pk(v, 0.f) & 0xffffu);
    }
}

// out = act(sc*x + sh): act 1 leaky(slope), 2 Snake(alpha)
extern "C" __global__ void tts_affine_act(const float* __restrict__ x, const float* __restrict__ sc,
                                          const float* __restrict__ sh, const float* __restrict__ alpha,
                                          float* out, int C, int T, int act, float slope) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)C * T) return;
    int c = (int)(i / T);
    float v = x[i] * sc[c] + sh[c];
    if (act == 1) { if (v < 0.f) v *= slope; }
    else if (act == 2) { float a = alpha[c]; float s = sinf(a * v); v += s * s / a; }
    out[i] = v;
}

// ConvTranspose1d with kernel 3, stride 2, padding 1, output padding 1 and one filter per channel.
extern "C" __global__ void tts_dw_convt(const float* __restrict__ x, const float* __restrict__ w,
                                        const float* __restrict__ b, float* out, int C, int T) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int To = 2 * T;
    if (i >= (long long)C * To) return;
    int c = (int)(i / To), to = (int)(i % To);
    float v = b[c];
    for (int kk = 0; kk < 3; kk++) {
        int num = to + 1 - kk;
        if (num >= 0 && (num & 1) == 0 && (num >> 1) < T) v += w[c * 3 + kk] * x[(long long)c * T + (num >> 1)];
    }
    out[i] = v;
}

// The overlap-add of a transposed convolution computed as a GEMM: cols [cout*k][tin] to
// out [cout][tout+lp] (+bias, + R), with `lp` reflected samples in front.
extern "C" __global__ void tts_col2im(const float* __restrict__ cols, const float* __restrict__ bias,
                                      const float* __restrict__ R, float* out, int cout, int k, int s, int p,
                                      int tin, int tout, int lp, int has_r) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int w = tout + lp;
    if (i >= (long long)cout * w) return;
    int co = (int)(i / w), o = (int)(i % w);
    int to = o - lp;
    if (to < 0) to = -to;
    float v = bias[co];
    for (int kk = 0; kk < k; kk++) {
        int num = to + p - kk;
        if (num >= 0 && num % s == 0) {
            int ti = num / s;
            if (ti < tin) v += cols[((long long)co * k + kk) * tin + ti];
        }
    }
    if (has_r) v += R[i];
    out[i] = v;
}

// Row layer norm over C of (x + R): out = norm * g + b, g from gamma (+1 when gplus).
// flags: 1 residual R, 2 affine, 4 gplus
extern "C" __global__ void tts_ln(const float* __restrict__ x, const float* __restrict__ R,
                                  const float* __restrict__ gamma, const float* __restrict__ beta, float* out,
                                  int C, int ldx, int ldo, int flags, float eps) {
    __shared__ float red[32];
    int row = blockIdx.x;
    const float* xr = x + (long long)row * ldx;
    const float* rr = R + (long long)row * ldx;
    float s = 0.f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) s += xr[c] + ((flags & 1) ? rr[c] : 0.f);
    float mean = tts_block_sum(s, red) / (float)C;
    float v = 0.f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = xr[c] + ((flags & 1) ? rr[c] : 0.f) - mean;
        v += d * d;
    }
    float rstd = rsqrtf(tts_block_sum(v, red) / (float)C + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float y = (xr[c] + ((flags & 1) ? rr[c] : 0.f) - mean) * rstd;
        if (flags & 2) y = y * ((flags & 4) ? 1.0f + gamma[c] : gamma[c]) + beta[c];
        out[(long long)row * ldo + c] = y;
    }
}

// LayerNorm over the channel axis of x [C][T] at every time step, then leaky(slope); in place.
extern "C" __global__ void tts_ln_cm(float* x, const float* __restrict__ gamma, const float* __restrict__ beta,
                                     int C, int T, float slope) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    float s = 0.f;
    for (int c = 0; c < C; c++) s += x[(long long)c * T + t];
    float mean = s / C, v = 0.f;
    for (int c = 0; c < C; c++) { float d = x[(long long)c * T + t] - mean; v += d * d; }
    float rstd = rsqrtf(v / C + 1e-5f);
    for (int c = 0; c < C; c++) {
        float y = (x[(long long)c * T + t] - mean) * rstd * gamma[c] + beta[c];
        x[(long long)c * T + t] = y < 0.f ? y * slope : y;
    }
}

// out[t][d] = table[ids[t]][d] (+ pos[t][d] + type[d] when pos is not null)
extern "C" __global__ void tts_gather(const float* __restrict__ table, const unsigned* __restrict__ ids,
                                      const float* __restrict__ pos, const float* __restrict__ typ, float* out,
                                      int T, int D, int has_pos) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * D) return;
    int t = (int)(i / D), d = (int)(i % D);
    float v = table[(long long)ids[t] * D + d];
    if (has_pos) v += pos[(long long)t * D + d] + typ[d];
    out[i] = v;
}

// out [C][R] = in [R][C]  (row strides ldi, ldo)
extern "C" __global__ void tts_transpose(const float* __restrict__ in, float* out, int R, int C, int ldi, int ldo) {
    __shared__ float tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        if (x < C && y + j < R) tile[threadIdx.y + j][threadIdx.x] = in[(long long)(y + j) * ldi + x];
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        if (x < R && y + j < C) out[(long long)(y + j) * ldo + x] = tile[threadIdx.x][threadIdx.y + j];
}

// A copy of a row-major block: dst[r*ldd + c0d + c] = src[r*lds + c0s + c]
extern "C" __global__ void tts_copy2d(const float* __restrict__ src, float* dst, int rows, int cols, int lds,
                                      int ldd, int c0s, int c0d) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * cols) return;
    int r = (int)(i / cols), c = (int)(i % cols);
    dst[(long long)r * ldd + c0d + c] = src[(long long)r * lds + c0s + c];
}

// dst[r][c0 + j] = v[j] for every row (the style columns of a token tensor)
extern "C" __global__ void tts_fill_cols(float* dst, const float* __restrict__ v, int rows, int ld, int c0, int n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * n) return;
    int r = (int)(i / n), j = (int)(i % n);
    dst[(long long)r * ld + c0 + j] = v[j];
}

// dst[l][c] = src[tok[l]][c]  (rows gathered; src row stride lds, dst row stride ldd)
extern "C" __global__ void tts_expand_rows(const float* __restrict__ src, const unsigned* __restrict__ tok,
                                           float* dst, int L, int C, int lds, int ldd) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)L * C) return;
    int l = (int)(i / C), c = (int)(i % C);
    dst[(long long)l * ldd + c] = src[(long long)tok[l] * lds + c];
}

// dst[c][l] = src[c][tok[l]]
extern "C" __global__ void tts_expand_cols(const float* __restrict__ src, const unsigned* __restrict__ tok,
                                           float* dst, int L, int C, int T) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)L * C) return;
    int c = (int)(i / L), l = (int)(i % L);
    dst[i] = src[(long long)c * T + tok[l]];
}

// duration[t] = sum_j sigmoid(dp[t][j]) / speed
extern "C" __global__ void tts_duration(const float* __restrict__ dp, float* dur, int T, int n, float inv_speed) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    float s = 0.f;
    for (int j = 0; j < n; j++) s += tts_sigmoid(dp[t * n + j]);
    dur[t] = s * inv_speed;
}

// Multi-head attention over all positions (no mask). q, k, v have row stride ld, out ldo; 64 per head.
extern "C" __global__ void tts_attn(const float* __restrict__ q, const float* __restrict__ k,
                                    const float* __restrict__ v, float* out, int T, int ld, int ldo) {
    extern __shared__ float sm[];
    float* sc = sm;          // T scores
    float* qs = sm + T;      // 64
    __shared__ float red[32];
    int i = blockIdx.x, h = blockIdx.y;
    const int HD = 64;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) qs[d] = q[(long long)i * ld + h * HD + d];
    __syncthreads();
    float mx = -3.0e38f;
    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        const float* kr = k + (long long)j * ld + h * HD;
        float s = 0.f;
        for (int d = 0; d < HD; d++) s += qs[d] * kr[d];
        s *= 0.125f;
        sc[j] = s;
        mx = fmaxf(mx, s);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); w++) mx = fmaxf(mx, red[w]);
    float z = 0.f;
    for (int j = threadIdx.x; j < T; j += blockDim.x) { float e = expf(sc[j] - mx); sc[j] = e; z += e; }
    float zsum = tts_block_sum(z, red);
    __syncthreads();
    if (threadIdx.x < HD) {
        float a = 0.f;
        for (int j = 0; j < T; j++) a += sc[j] * v[(long long)j * ld + h * HD + threadIdx.x];
        out[(long long)i * ldo + h * HD + threadIdx.x] = a / zsum;
    }
}

// One bidirectional LSTM layer, hidden size 256, one block per direction. gx is
// [T][2][1024] (input projections with both biases), whht [2][256][1024] (recurrent weights, input
// index major), output h at out[t*ldo + dir*256 + u], or channel-major out[(dir*256+u)*T + t] when cm.
extern "C" __global__ void __launch_bounds__(1024) tts_lstm(const float* __restrict__ gx, const float* __restrict__ whht, float* out,
                                    int T, int ldo, int cm) {
    __shared__ float hs[2][256];
    __shared__ float gs[1024];
    int dir = blockIdx.x, j = threadIdx.x;
    float c = 0.f;
    if (j < 256) { hs[0][j] = 0.f; hs[1][j] = 0.f; }
    __syncthreads();
    const float* wp = whht + (long long)dir * 256 * 1024 + j;
    int cur = 0;
    for (int step = 0; step < T; step++) {
        int t = dir ? T - 1 - step : step;
        float g = gx[((long long)t * 2 + dir) * 1024 + j];
        const float* h = hs[cur];
        #pragma unroll 16
        for (int k = 0; k < 256; k++) g += wp[(long long)k * 1024] * h[k];
        gs[j] = g;
        __syncthreads();
        if (j < 256) {
            float ig = tts_sigmoid(gs[j]), fg = tts_sigmoid(gs[256 + j]), gg = tanhf(gs[512 + j]),
                  og = tts_sigmoid(gs[768 + j]);
            c = fg * c + ig * gg;
            float hv = og * tanhf(c);
            hs[cur ^ 1][j] = hv;
            if (cm) out[((long long)dir * 256 + j) * T + t] = hv;
            else out[(long long)t * ldo + dir * 256 + j] = hv;
        }
        __syncthreads();
        cur ^= 1;
    }
}

// `tts_lstm` spread over 64 blocks: 32 per direction, each owning 8 hidden units (their 32 gate
// columns of the recurrent weights stay in shared memory). The blocks of one direction exchange the
// hidden state through `hbuf` [2][2][256] words of 64 bits, a value and the number of the step that wrote
// it in one word: a block starts its next step when every word it needs carries the previous step's
// number, so a step costs one write and one read of the level-2 cache and no counter. `hbuf` is zeroed
// before the launch.
extern "C" __global__ void __launch_bounds__(256) tts_lstm_coop(const float* __restrict__ gx, const float* __restrict__ whht, float* out,
                                    unsigned long long* hbuf, int T, int ldo, int cm) {
    __shared__ float Ws[256][32];
    __shared__ float hs[256];
    __shared__ float part[8][32];
    __shared__ float gs[32];
    int dir = blockIdx.x >> 5, blk = blockIdx.x & 31, tid = threadIdx.x;
    int c = tid & 31, s = tid >> 5;
    for (int e = tid; e < 256 * 32; e += 256) {
        int k = e >> 5, cc = e & 31;
        Ws[k][cc] = whht[((long long)dir * 256 + k) * 1024 + (cc & 3) * 256 + blk * 8 + (cc >> 2)];
    }
    unsigned long long* hb = hbuf + dir * 512;
    float cell = 0.f;
    for (int step = 0; step < T; step++) {
        int t = dir ? T - 1 - step : step;
        float gxv = 0.f;
        if (tid < 32) gxv = gx[((long long)t * 2 + dir) * 1024 + (tid & 3) * 256 + blk * 8 + (tid >> 2)];
        if (step == 0) hs[tid] = 0.f;
        else {
            const unsigned long long* p = hb + ((step - 1) & 1) * 256 + tid;
            unsigned long long v;
            do { asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); } while ((int)(v >> 32) != step);
            hs[tid] = __uint_as_float((unsigned)(v & 0xffffffffull));
        }
        __syncthreads();
        float a = 0.f;
        #pragma unroll
        for (int kk = 0; kk < 32; kk++) a += Ws[s * 32 + kk][c] * hs[s * 32 + kk];
        part[s][c] = a;
        __syncthreads();
        if (tid < 32) {
            float g = 0.f;
            #pragma unroll
            for (int q = 0; q < 8; q++) g += part[q][tid];
            gs[tid] = g + gxv;
        }
        __syncthreads();
        if (tid < 8) {
            float ig = tts_sigmoid(gs[tid * 4]), fg = tts_sigmoid(gs[tid * 4 + 1]), gg = tanhf(gs[tid * 4 + 2]),
                  og = tts_sigmoid(gs[tid * 4 + 3]);
            cell = fg * cell + ig * gg;
            float hv = og * tanhf(cell);
            int u = blk * 8 + tid;
            unsigned long long w = (unsigned long long)__float_as_uint(hv) | ((unsigned long long)(step + 1) << 32);
            asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(hb + (step & 1) * 256 + u), "l"(w) : "memory");
            if (cm) out[((long long)dir * 256 + u) * T + t] = hv;
            else out[(long long)t * ldo + dir * 256 + u] = hv;
        }
        __syncthreads();
    }
}

// ---- the vocoder's excitation ------------------------------------------------------------------

__device__ __forceinline__ float tts_rad(const float* f0, int j, int h, const float* ini) {
    float v = (f0[j / 300] * (float)(h + 1)) / 24000.0f;
    float r = v - floorf(v);
    if (j == 0) r += ini[h];
    return r;
}

// Phase of harmonic h at every coarse point: the excitation's radians per sample, sampled at 1/300,
// summed in double, scaled back by 300. One block of one thread per harmonic.
extern "C" __global__ void tts_src_phase(const float* __restrict__ f0, const float* __restrict__ ini,
                                         float* phase, int m) {
    if (threadIdx.x != 0) return;
    int h = blockIdx.x, n = m * 300;
    double cum = 0.0;
    for (int i = 0; i < m; i++) {
        float p = fmaxf(((float)i + 0.5f) * 300.0f - 0.5f, 0.f);
        int i0 = min((int)floorf(p), n - 1), i1 = min(i0 + 1, n - 1);
        float l = p - (float)i0;
        float co = tts_rad(f0, i0, h, ini) * (1.0f - l) + tts_rad(f0, i1, h, ini) * l;
        cum += (double)co;
        phase[h * m + i] = ((float)cum * 2.0f) * PI_F * 300.0f;
    }
}

__device__ __forceinline__ unsigned tts_hash(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

// har[j] = tanh(linear(sines * uv + noise)); noise from `given` [n][9] when has_given, else a hash.
extern "C" __global__ void tts_source(const float* __restrict__ f0, const float* __restrict__ phase,
                                      const float* __restrict__ lw, const float* __restrict__ lb,
                                      const float* __restrict__ given, float* har, int m, int n, int has_given,
                                      unsigned seed) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float p = fmaxf(((float)j + 0.5f) * (1.0f / 300.0f) - 0.5f, 0.f);
    int i0 = min((int)floorf(p), m - 1), i1 = min(i0 + 1, m - 1);
    float l = p - (float)i0;
    bool voiced = f0[j / 300] > 10.0f;
    float uv = voiced ? 1.0f : 0.0f, amp = voiced ? 0.003f : 0.1f / 3.0f;
    float a = lb[0];
    for (int h = 0; h < 9; h++) {
        float ph = phase[h * m + i0] * (1.0f - l) + phase[h * m + i1] * l;
        float s = sinf(ph) * 0.1f;
        float nz;
        if (has_given) nz = given[(long long)j * 9 + h];
        else {
            unsigned a1 = tts_hash(seed ^ (unsigned)(j * 9 + h) * 2654435761u), a2 = tts_hash(a1 + 0x9e3779b9u);
            float u1 = ((float)(a1 >> 8) + 1.0f) * (1.0f / 16777217.0f), u2 = (float)(a2 >> 8) * (1.0f / 16777216.0f);
            nz = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * PI_F * u2);
        }
        a += lw[h] * (s * uv + nz * amp);
    }
    har[j] = tanhf(a);
}

// STFT (n_fft 20, hop 5, periodic Hann, centred with reflect padding): out [22][frames], magnitudes
// then angles.
extern "C" __global__ void tts_stft(const float* __restrict__ x, float* out, int n, int frames) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 11 * frames) return;
    int b = idx / frames, f = idx % frames;
    float re = 0.f, im = 0.f;
    for (int i = 0; i < 20; i++) {
        int p = f * 5 + i - 10;
        if (p < 0) p = -p;
        if (p >= n) p = 2 * (n - 1) - p;
        float w = 0.5f - 0.5f * cosf(2.0f * PI_F * (float)i / 20.0f);
        float a = 2.0f * PI_F * (float)((b * i) % 20) / 20.0f;
        float v = x[p] * w;
        re += v * cosf(a);
        im -= v * sinf(a);
    }
    out[(long long)b * frames + f] = sqrtf(re * re + im * im);
    out[(long long)(11 + b) * frames + f] = atan2f(im, re);
}

// Inverse STFT of exp(post[0..11]) at the phase sin(post[11..22]); output n = 5*(frames-1) samples.
extern "C" __global__ void tts_istft(const float* __restrict__ post, float* out, int frames, int n) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n) return;
    int p = q + 10;
    int f0 = max(0, (p - 19 + 4) / 5), f1 = min(frames - 1, p / 5);
    float y = 0.f, env = 0.f;
    for (int f = f0; f <= f1; f++) {
        int i = p - f * 5;
        if (i < 0 || i >= 20) continue;
        float w = 0.5f - 0.5f * cosf(2.0f * PI_F * (float)i / 20.0f);
        float acc = 0.f;
        for (int b = 0; b < 11; b++) {
            float mag = expf(post[(long long)b * frames + f]);
            float ph = sinf(post[(long long)(11 + b) * frames + f]);
            float a = 2.0f * PI_F * (float)((b * i) % 20) / 20.0f;
            float re = mag * cosf(ph), im = mag * sinf(ph);
            float term = (b == 0 || b == 10) ? re * cosf(a) : 2.0f * (re * cosf(a) - im * sinf(a));
            acc += term;
        }
        y += acc * (1.0f / 20.0f) * w;
        env += w * w;
    }
    out[q] = y / env;
}
"#;
