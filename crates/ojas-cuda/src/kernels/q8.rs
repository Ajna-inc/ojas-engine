//! The convolution on 8-bit integers: signed 8-bit activations and weights, 32-bit integer sums on the
//! tensor cores (`mma.m16n8k32.s8`, twice the rate of the 16-bit float ones on this card), the sums scaled
//! back to real values per output channel in the epilogue, then the bias and the activation, and the result
//! written as f16, as 8-bit integers (for the next quantised conv: `round(v / output_scale)`), or both.
//!
//! The block is the f16 `Tn` kernel's: 256 x 128, 256 threads, 8 warps of 64 x 64, shared rows of 64 bytes
//! with the 16-byte chunks swizzled; a stage holds k = 64 (64 bytes a row, which is what 32 halves were),
//! so the copies, the swizzle and the ldmatrix addresses are the same, and one k16 step of halves becomes
//! one k32 step of bytes.

pub const Q8_ENTRY: &str = "cnn_igemm_q8";
/// `q = clamp(round(x * inv_scale), -127, 127)` over `count` values of `c` channels at pixel stride `cs`
/// (x and y are the same layout; the launch offsets name the channel slice).
pub const QUANT_ENTRY: &str = "cnn_quant_s8";
/// The same, 8 values to a thread (`c`, `cs` and the offsets multiples of 8, `count` a multiple of 8).
pub const QUANT8_ENTRY: &str = "cnn_quant_s8x8";
/// Stages of the copy pipeline; dynamic shared memory is `STAGES * (256 + 128) * 64` bytes.
pub const Q8_STAGES: u32 = 4;
pub const Q8_SHARED: u32 = Q8_STAGES * (256 + 128) * 64;

const BODY: &str = r#"
#ifndef CNN_ACT_FLOOR
#define CNN_ACT_FLOOR 13
#endif
typedef signed char s8;
__device__ __noinline__ float q8_act_slow(float v, int act) { return cnn_act_f(v, act); }

template <bool MT>
__device__ __forceinline__ void cnn_igemm_q8_impl(const s8* x, const s8* w, __half* y, s8* y8,
    const int* xoff, const int* yoff, const int* toff, const float* wsc, const float* bias, float inv_sy,
    int M, int N, int K, int kpad, int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    constexpr int BM = 256, BN = 128, ST = @ST@, BK = 64, MI = 4, NI = 8;
    constexpr int AS = BM * 64, BS = BN * 64;
    extern __shared__ __align__(128) unsigned char smem_t[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem_t);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp & 3, wn = warp >> 2;
    bool nfirst = M > N && (M + BM - 1) / BM <= 65535;
    const int m0 = (nfirst ? blockIdx.y : blockIdx.x) * BM, n0 = (nfirst ? blockIdx.x : blockIdx.y) * BN;
    const int ch = tid & 3, rr = tid >> 2;
    const bool dense = !MT && iimg == opix * cin;
    const s8* asrc[4]; bool aval[4]; unsigned adst[4];
    #pragma unroll
    for (int it = 0; it < 4; it++) {
        int r = rr + it * 64, m = m0 + r;
        aval[it] = m < M;
        long long ro = !aval[it] ? 0 : dense ? (long long)m * cin : (long long)(m / opix) * iimg + xoff[m % opix];
        asrc[it] = x + ro + ch * 16;
        adst[it] = sbase + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4);
    }
    const s8* bsrc[2]; int bbytes[2]; unsigned bdst[2];
    #pragma unroll
    for (int it = 0; it < 2; it++) {
        int r = rr + it * 64, n = n0 + r;
        bbytes[it] = n < N ? 16 : 0;
        bsrc[it] = w + (long long)(n < N ? n : 0) * kpad + ch * 16;
        bdst[it] = sbase + ST * AS + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4);
    }
    #define Q8_LOAD(stage, k0) do { \
        int kk = (k0) + ch * 16, koff = (k0), abytes = kk < K ? 16 : 0; \
        if (MT) { int tap = kk / cin; koff = toff[tap] + (k0) - tap * cin; } \
        _Pragma("unroll") \
        for (int it = 0; it < 4; it++) \
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(adst[it] + (stage) * AS), "l"(asrc[it] + koff), "r"(aval[it] ? abytes : 0)); \
        _Pragma("unroll") \
        for (int it = 0; it < 2; it++) \
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bdst[it] + (stage) * BS), "l"(bsrc[it] + (k0)), "r"(bbytes[it])); \
        asm volatile("cp.async.commit_group;\n" ::); \
    } while (0)
    int acc[MI][NI][4];
    #pragma unroll
    for (int a = 0; a < MI; a++)
        #pragma unroll
        for (int b = 0; b < NI; b++)
            #pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0;
    const int nk = (K + BK - 1) / BK;
    #pragma unroll
    for (int s = 0; s < ST - 1; s++) { if (s < nk) { Q8_LOAD(s, s * BK); } else { asm volatile("cp.async.commit_group;\n" ::); } }
    const int xa = ((lane & 15) >> 1) & 3, xb = ((lane & 7) >> 1) & 3;
    unsigned aaddr[2], baddr[2];
    #pragma unroll
    for (int q = 0; q < 2; q++) {
        aaddr[q] = sbase + (wm * 64 + (lane & 15)) * 64 + (((2 * q + (lane >> 4)) ^ xa) << 4);
        baddr[q] = sbase + ST * AS + (wn * 64 + (lane >> 4) * 8 + (lane & 7)) * 64 + (((2 * q + ((lane >> 3) & 1)) ^ xb) << 4);
    }
    unsigned fa[2][MI][4], fb[2][NI][2];
    #define Q8_FRAGS(buf, stage, q) do { \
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
    Q8_FRAGS(0, 0, 0);
    int cur = 0;
    #pragma unroll 2
    for (int kt = 0; kt < nk; ++kt) {
        #pragma unroll
        for (int q = 0; q < 2; q++) {
            if (q == 0) {
                int nx = kt + ST - 1;
                if (nx < nk) { Q8_LOAD(cur == 0 ? ST - 1 : cur - 1, nx * BK); } else { asm volatile("cp.async.commit_group;\n" ::); }
                Q8_FRAGS(1, cur, 1);
            } else if (kt + 1 < nk) {
                asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2));
                __syncthreads();
                Q8_FRAGS(0, cur + 1 == ST ? 0 : cur + 1, 0);
            }
            #pragma unroll
            for (int mi = 0; mi < MI; mi++)
                #pragma unroll
                for (int ni = 0; ni < NI; ni++)
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(acc[mi][ni][0]), "+r"(acc[mi][ni][1]), "+r"(acc[mi][ni][2]), "+r"(acc[mi][ni][3])
                        : "r"(fa[q][mi][0]), "r"(fa[q][mi][1]), "r"(fa[q][mi][2]), "r"(fa[q][mi][3]), "r"(fb[q][ni][0]), "r"(fb[q][ni][1]));
        }
        cur = cur + 1 == ST ? 0 : cur + 1;
    }
    #undef Q8_LOAD
    #undef Q8_FRAGS
    // Epilogue in two passes of 128 rows (the 32-bit sums of all 256 would not fit the stages' shared
    // memory): the warps of the pass write their sums to shared memory, then every thread takes 8
    // channels of a row, applies scale, bias and activation, and writes 16 bytes (f16) or 8 bytes (int8).
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    constexpr int EP = BN + 8;  // ints to a row: the 8-byte writes of a half-warp do not collide
    int* et = (int*)smem_t;
    const int R = lane >> 2, Q = lane & 3;
    const bool dense_out = oimg == opix * N;
    const int ec = tid & 15, nc = n0 + ec * 8;
    float es[8], eb[8], ef[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        bool in = nc + j < N;
        es[j] = in ? wsc[nc + j] : 0.f;
        eb[j] = has_bias && in ? bias[nc + j] : 0.f;
        ef[j] = act == CNN_ACT_FLOOR && in ? bias[N + nc + j] : 0.f;
    }
    #pragma unroll 1
    for (int pass = 0; pass < 2; pass++) {
        if ((wm >> 1) == pass) {
            #pragma unroll
            for (int mi = 0; mi < MI; mi++)
                #pragma unroll
                for (int hh = 0; hh < 2; hh++)
                    #pragma unroll
                    for (int ni = 0; ni < NI; ni++)
                        *(int2*)(et + ((wm & 1) * 64 + mi * 16 + hh * 8 + R) * EP + wn * 64 + ni * 8 + 2 * Q) =
                            make_int2(acc[mi][ni][hh * 2], acc[mi][ni][hh * 2 + 1]);
        }
        __syncthreads();
        #pragma unroll 1
        for (int it = 0; it < 8; it++) {
            int r = (tid >> 4) + it * 16, m = m0 + pass * 128 + r;
            if (m >= M || nc >= N) continue;
            long long yo = (dense_out ? (long long)m * N : (long long)(m / opix) * oimg + yoff[m % opix]) + nc;
            int4 s0 = *(const int4*)(et + r * EP + ec * 8), s1 = *(const int4*)(et + r * EP + ec * 8 + 4);
            int sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#ifdef OJAS_Q8_MATMUL
            // rows were quantised one by one: each has its own scale (in the slot a dense
            // conv leaves unread), and the result is f32
            const float sx = ((const float*)xoff)[m];
            float* to = (float*)y + yo;
            #pragma unroll
            for (int j = 0; j < 8; j += 4) {
                const float4 r4 = make_float4((float)sv[j] * es[j] * sx + eb[j], (float)sv[j + 1] * es[j + 1] * sx + eb[j + 1],
                    (float)sv[j + 2] * es[j + 2] * sx + eb[j + 2], (float)sv[j + 3] * es[j + 3] * sx + eb[j + 3]);
                // N and the row's start are multiples of 4 for every matrix here
                if (nc + j + 4 <= N) *(float4*)(to + j) = r4;
            }
            continue;
#endif
            union { uint4 u; __half h[8]; } o16;
            union { uint2 u; s8 b[8]; } o8;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                float v = (float)sv[j] * es[j] + eb[j];
                if (act == CNN_ACT_FLOOR) v = fmaxf(v, ef[j]);
                else if (act == 1) v = __fdividef(v, 1.f + __expf(-v));
                else if (act == 2) v = __fdividef(1.f, 1.f + __expf(-v));
                else if (act != 0) v = q8_act_slow(v, act);
                o16.h[j] = __float2half(v);
                o8.b[j] = (s8)max(-127, min(127, __float2int_rn(v * inv_sy)));
            }
            if (y) {
                if (nc + 8 <= N && (((size_t)y + yo * 2) & 15) == 0) *(uint4*)(y + yo) = o16.u;
                else {
                    #pragma unroll
                    for (int j = 0; j < 8; j++) if (nc + j < N) y[yo + j] = o16.h[j];
                }
            }
            if (y8) {
                if (nc + 8 <= N && (((size_t)y8 + yo) & 7) == 0) *(uint2*)(y8 + yo) = o8.u;
                else {
                    #pragma unroll
                    for (int j = 0; j < 8; j++) if (nc + j < N) y8[yo + j] = o8.b[j];
                }
            }
        }
        __syncthreads();
    }
}
extern "C" __global__ void cnn_quant_s8(const __half* x, s8* y, int count, int c, int cs, unsigned inv_bits) {
    const float inv = __uint_as_float(inv_bits);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int p = i / c, ch = i - p * c;
        long long o = (long long)p * cs + ch;
        y[o] = (s8)max(-127, min(127, __float2int_rn(__half2float(x[o]) * inv)));
    }
}
extern "C" __global__ void cnn_quant_s8x8(const __half* x, s8* y, int count, int c, int cs, unsigned inv_bits) {
    const float inv = __uint_as_float(inv_bits);
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8; i < count; i += gridDim.x * blockDim.x * 8) {
        int p = i / c, ch = i - p * c;
        long long o = (long long)p * cs + ch;
        union { uint4 u; __half h[8]; } in;
        union { uint2 u; s8 b[8]; } out;
        in.u = *(const uint4*)(x + o);
        #pragma unroll
        for (int j = 0; j < 8; j++) out.b[j] = (s8)max(-127, min(127, __float2int_rn(__half2float(in.h[j]) * inv)));
        *(uint2*)(y + o) = out.u;
    }
}
// bufs: x, w, y, y8, xoff, yoff, toff, wsc, bias. `outs`: bit 0 writes y (f16), bit 1 writes y8.
extern "C" __global__ void __launch_bounds__(256, 1) cnn_igemm_q8(const s8* x, const s8* w, __half* y, s8* y8,
    const int* xoff, const int* yoff, const int* toff, const float* wsc, const float* bias,
    int M, int N, int K, int kpad, int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias,
    int outs, unsigned inv_sy_bits) {
    const float inv_sy = __uint_as_float(inv_sy_bits);
    __half* yy = (outs & 1) ? y : nullptr;
    s8* yy8 = (outs & 2) ? y8 : nullptr;
    if (ntaps == 1) cnn_igemm_q8_impl<false>(x, w, yy, yy8, xoff, yoff, toff, wsc, bias, inv_sy, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
    else cnn_igemm_q8_impl<true>(x, w, yy, yy8, xoff, yoff, toff, wsc, bias, inv_sy, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
"#;

/// The source of `cnn_igemm_q8` (everything the generated kernels start with, then the kernel).
pub fn source() -> String {
    format!("{}\n{}", super::cnn::generated_prelude(), BODY.replace("@ST@", &Q8_STAGES.to_string()))
}
