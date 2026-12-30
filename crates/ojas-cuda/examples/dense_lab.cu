// Variants of the one-row Q4L matvec, each with the arguments (x, w4, y, qa, qb, K, N): the lab times them on the shapes
// of a dense model's matmuls, with the weights of 16 layers in turn so that none is in the cache.
#include <cuda_fp16.h>

__device__ __forceinline__ unsigned lab_nib2h(unsigned byte) { return 0x64006400u | (byte & 0x0fu) | ((byte & 0xf0u) << 12); }
__device__ __forceinline__ __half2 lab_deq2(unsigned byte, __half2 a2, __half2 c2) {
    const __half2 k1024 = __floats2half2_rn(1024.f, 1024.f);
    unsigned h = lab_nib2h(byte);
    __half2 q = __hsub2(*(const __half2*)&h, k1024);
    return __hfma2(q, a2, c2);
}
// one 32-block: 16 weight bytes (as uint4) against 32 activations (4 uint4), added to acc in ascending order
__device__ __forceinline__ void lab_block(float& acc, const uint4& b, const uint4* xv, __half2 a2, __half2 c2) {
    const unsigned wd[4] = {b.x, b.y, b.z, b.w};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const __half2* xh = (const __half2*)&xv[i];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 f = __half22float2(lab_deq2((wd[i] >> (8 * j)) & 0xffu, a2, c2));
            float2 g = __half22float2(xh[j]);
            acc = fmaf(f.x, g.x, acc);
            acc = fmaf(f.y, g.y, acc);
        }
    }
}
__device__ __forceinline__ float lab_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// V0: the engine's kernel: dequantise to f16 in shared memory, then products in f32; two blocks in flight
__device__ __forceinline__ void lab_put32(__half* d, const unsigned* o) {
    #pragma unroll
    for (int i = 0; i < 4; i++) *(uint4*)(d + 8 * i) = make_uint4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
}
struct LabQ4L {
    const unsigned char* w; const __half* qa; const __half* qb; int K;
    uint4 b; __half2 a2, c2;
    __device__ __forceinline__ void fetch(int n, int k) {
        b = *(const uint4*)(w + (long long)n * (K >> 1) + (k >> 1));
        long long bi = (long long)n * (K >> 5) + (k >> 5);
        a2 = __half2half2(qa[bi]); c2 = __half2half2(qb[bi]);
    }
    __device__ __forceinline__ void put(__half* d) const {
        unsigned o[16];
        const unsigned wd[4] = {b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) { __half2 v = lab_deq2((wd[i] >> (8 * j)) & 0xffu, a2, c2); o[4 * i + j] = *(unsigned*)&v; }
        lab_put32(d, o);
    }
};
extern "C" __global__ void __launch_bounds__(256) v0(const __half* x, const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N) {
    __shared__ __align__(16) __half slot[8][32][40];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    LabQ4L wa, wb; wa.w = wb.w = w4; wa.qa = wb.qa = qa; wa.qb = wb.qb = qb; wa.K = wb.K = K;
    float acc = 0.f;
    __half* my = &slot[warp][lane][0];
    auto consume = [&](const LabQ4L& f, int k) {
        f.put(my);
        asm volatile("" ::: "memory");
        const uint4* wv = (const uint4*)my;
        const uint4* xv = (const uint4*)(x + k);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint4 a = wv[i], b = __ldg(xv + i);
            const __half2* ah = (const __half2*)&a;
            const __half2* bh = (const __half2*)&b;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 fa = __half22float2(ah[j]), fb = __half22float2(bh[j]);
                acc = fmaf(fa.x, fb.x, acc); acc = fmaf(fa.y, fb.y, acc);
            }
        }
        asm volatile("" ::: "memory");
    };
    if (n < N) {
        int k = lane * 32;
        if (k < K) wa.fetch(n, k);
        for (; k < K; k += 2048) {
            const int k2 = k + 1024, k3 = k + 2048;
            if (k2 < K) wb.fetch(n, k2);
            consume(wa, k);
            if (k3 < K) wa.fetch(n, k3);
            if (k2 < K) consume(wb, k2);
        }
    }
    acc = lab_warp_sum(acc);
    if (n < N && lane == 0) y[n] = acc;
}

// B/C: the same assignment of blocks to lanes and the same sums, without the shared-memory round trip; R rows to a
// warp share the activation loads; two steps of K in flight
template <int R>
__device__ __forceinline__ void lab_direct(const __half* x, const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * R;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int k0 = lane * 32; k0 < K; k0 += 2048) {
        const int k1 = k0 + 1024;
        uint4 b[2][R]; __half2 a2[2][R], c2[2][R];
        #pragma unroll
        for (int s = 0; s < 2; s++) {
            const int k = s ? k1 : k0;
            #pragma unroll
            for (int r = 0; r < R; r++) {
                const int n = min(n0 + r, N - 1);
                if (k < K) {
                    b[s][r] = *(const uint4*)(w4 + (long long)n * (K >> 1) + (k >> 1));
                    const long long bi = (long long)n * (K >> 5) + (k >> 5);
                    a2[s][r] = __half2half2(qa[bi]); c2[s][r] = __half2half2(qb[bi]);
                }
            }
        }
        #pragma unroll
        for (int s = 0; s < 2; s++) {
            const int k = s ? k1 : k0;
            if (k < K) {
                const uint4* xp = (const uint4*)(x + k);
                uint4 xv[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) xv[i] = __ldg(xp + i);
                #pragma unroll
                for (int r = 0; r < R; r++) lab_block(acc[r], b[s][r], xv, a2[s][r], c2[s][r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        float v = lab_warp_sum(acc[r]);
        if (n0 + r < N && lane == 0) y[n0 + r] = v;
    }
}
extern "C" __global__ void __launch_bounds__(256) vb1(const __half* x, const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N) { lab_direct<1>(x, w4, y, qa, qb, K, N); }
extern "C" __global__ void __launch_bounds__(256) vb2(const __half* x, const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N) { lab_direct<2>(x, w4, y, qa, qb, K, N); }
extern "C" __global__ void __launch_bounds__(256) vb4(const __half* x, const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N) { lab_direct<4>(x, w4, y, qa, qb, K, N); }

// E: a lane takes two consecutive blocks (32 contiguous bytes, the scales as 4-byte loads), R rows to a warp, a step of
// the row's K in flight; a different order of the f32 sums
template <int R, int D>
__device__ __forceinline__ void lab_pair(const __half* x, const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * R;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int k0 = lane * 64; k0 < K; k0 += 2048 * D) {
        uint4 b[D][R][2]; unsigned sa[D][R], sb[D][R];
        #pragma unroll
        for (int s = 0; s < D; s++) {
            const int k = k0 + 2048 * s;
            #pragma unroll
            for (int r = 0; r < R; r++) {
                const int n = min(n0 + r, N - 1);
                if (k < K) {
                    const uint4* p = (const uint4*)(w4 + (long long)n * (K >> 1) + (k >> 1));
                    b[s][r][0] = p[0]; b[s][r][1] = p[1];
                    const long long bi = (long long)n * (K >> 5) + (k >> 5);
                    sa[s][r] = *(const unsigned*)(qa + bi); sb[s][r] = *(const unsigned*)(qb + bi);
                }
            }
        }
        #pragma unroll
        for (int s = 0; s < D; s++) {
            const int k = k0 + 2048 * s;
            if (k < K) {
                const uint4* xp = (const uint4*)(x + k);
                uint4 xv[8];
                #pragma unroll
                for (int i = 0; i < 8; i++) xv[i] = __ldg(xp + i);
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const unsigned ua = sa[s][r] >> (16 * h), ub = sb[s][r] >> (16 * h);
                        const unsigned short ha = (unsigned short)ua, hb = (unsigned short)ub;
                        lab_block(acc[r], b[s][r][h], xv + 4 * h, __half2half2(*(const __half*)&ha), __half2half2(*(const __half*)&hb));
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        float v = lab_warp_sum(acc[r]);
        if (n0 + r < N && lane == 0) y[n0 + r] = v;
    }
}
extern "C" __global__ void __launch_bounds__(256) ve1(const __half* x, const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N) { lab_pair<1, 1>(x, w4, y, qa, qb, K, N); }
extern "C" __global__ void __launch_bounds__(256) ve2(const __half* x, const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N) { lab_pair<2, 1>(x, w4, y, qa, qb, K, N); }
extern "C" __global__ void __launch_bounds__(256) ve4(const __half* x, const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N) { lab_pair<4, 1>(x, w4, y, qa, qb, K, N); }
extern "C" __global__ void __launch_bounds__(256) ve1d2(const __half* x, const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N) { lab_pair<1, 2>(x, w4, y, qa, qb, K, N); }
extern "C" __global__ void __launch_bounds__(256) ve2d2(const __half* x, const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N) { lab_pair<2, 2>(x, w4, y, qa, qb, K, N); }
