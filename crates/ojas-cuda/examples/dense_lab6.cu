// Variants of the one-row Q6_K matvec: x (f16), w (in place, 210 bytes a super-block of 256), or the planar layout
// (ql[N][K/2], qh[N][K/4], sc[N][K/16], d[N][K/256]), y (f32), K, N.
#include <cuda_fp16.h>
__device__ __forceinline__ float lab_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ void lab_put32(__half* d, const unsigned* o) {
    #pragma unroll
    for (int i = 0; i < 4; i++) *(uint4*)(d + 8 * i) = make_uint4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
}
struct LabQ6K {
    const unsigned char* w; int K;
    unsigned ql[8], qh[8]; float sc0, sc1; int shl, shh;
    __device__ __forceinline__ void fetch(int n, int k) {
        const unsigned char* b = w + ((long long)n * (K >> 8) + (k >> 8)) * 210;
        int io = k & 255, h = io >> 7, q = (io & 127) >> 5;
        float dq = __half2float(*(const __half*)(b + 208));
        const signed char* sc = (const signed char*)b + 192 + h * 8 + 2 * q;
        sc0 = dq * (float)sc[0];
        sc1 = dq * (float)sc[1];
        const unsigned short* pl = (const unsigned short*)(b + h * 64 + (q & 1) * 32);
        const unsigned short* ph = (const unsigned short*)(b + 128 + h * 32);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            ql[i] = (unsigned)pl[2 * i] | ((unsigned)pl[2 * i + 1] << 16);
            qh[i] = (unsigned)ph[2 * i] | ((unsigned)ph[2 * i + 1] << 16);
        }
        shl = (q >= 2) ? 4 : 0;
        shh = 2 * q;
    }
    __device__ __forceinline__ void put(__half* d) const {
        unsigned o[16];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float sc = i < 4 ? sc0 : sc1;
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                float v[2];
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    int bit = 16 * j + 8 * e;
                    unsigned lo = ((ql[i] >> bit) >> shl) & 15u;
                    unsigned hi = ((qh[i] >> bit) >> shh) & 3u;
                    v[e] = sc * (float)((int)(lo | (hi << 4)) - 32);
                }
                __half2 hv = __floats2half2_rn(v[0], v[1]);
                o[2 * i + j] = *(unsigned*)&hv;
            }
        }
        lab_put32(d, o);
    }
};
extern "C" __global__ void __launch_bounds__(256) q6_0(const __half* x, const unsigned char* w, const unsigned char*, const unsigned char*, const unsigned char*, const unsigned char*, float* y, int K, int N) {
    __shared__ __align__(16) __half slot[8][32][40];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    LabQ6K wa, wb; wa.w = wb.w = w; wa.K = wb.K = K;
    float acc = 0.f;
    __half* my = &slot[warp][lane][0];
    auto consume = [&](const LabQ6K& f, int k) {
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

// planar: a lane takes two consecutive 32-runs (the same super-block), R rows a warp, a step of K in flight
__device__ __forceinline__ void q6p_run(float& acc, const uint4& qv, const uint2& qh, __half2 s0, __half2 s1, const uint4* xv) {
    const __half2 k1056 = __floats2half2_rn(1056.f, 1056.f);
    const unsigned wd[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        const unsigned u = wd[w];
        const unsigned h16 = ((w < 2 ? qh.x : qh.y) >> (16 * (w & 1))) & 0xffffu;
        const __half2 sc = w < 2 ? s0 : s1;
        const __half2* xh = (const __half2*)&xv[w];
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            const unsigned lo = (u >> (8 * p)) & 15u, hi = (u >> (8 * p + 4)) & 15u;
            const unsigned f0 = (h16 >> (4 * p)) & 3u, f1 = (h16 >> (4 * p + 2)) & 3u;
            unsigned bits = 0x64006400u | lo | (f0 << 4) | ((hi | (f1 << 4)) << 16);
            __half2 v = __hmul2(__hsub2(*(const __half2*)&bits, k1056), sc);
            float2 f = __half22float2(v), g = __half22float2(xh[p]);
            acc = fmaf(f.x, g.x, acc); acc = fmaf(f.y, g.y, acc);
        }
    }
}
template <int R>
__device__ __forceinline__ void lab_q6p(const __half* x, const unsigned char* ql, const unsigned char* qh, const unsigned char* sc, const unsigned char* dd, float* y, int K, int N) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * R;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int k0 = lane * 64; k0 < K; k0 += 2048) {
        uint4 q[R][2]; uint2 h[R][2]; unsigned s[R]; unsigned short d[R];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            const int n = min(n0 + r, N - 1);
            const uint4* pq = (const uint4*)(ql + (long long)n * (K >> 1) + (k0 >> 1));
            q[r][0] = pq[0]; q[r][1] = pq[1];
            const uint2* ph = (const uint2*)(qh + (long long)n * (K >> 2) + (k0 >> 2));
            h[r][0] = ph[0]; h[r][1] = ph[1];
            s[r] = *(const unsigned*)(sc + (long long)n * (K >> 4) + (k0 >> 4));
            d[r] = *(const unsigned short*)(dd + ((long long)n * (K >> 8) + (k0 >> 8)) * 2);
        }
        const uint4* xp = (const uint4*)(x + k0);
        uint4 xv[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) xv[i] = __ldg(xp + i);
        #pragma unroll
        for (int r = 0; r < R; r++) {
            const float dq = __half2float(*(const __half*)&d[r]);
            #pragma unroll
            for (int t = 0; t < 2; t++) {
                const signed char* sb = (const signed char*)&s[r] + 2 * t;
                __half2 s0 = __half2half2(__float2half(dq * (float)sb[0])), s1 = __half2half2(__float2half(dq * (float)sb[1]));
                q6p_run(acc[r], q[r][t], h[r][t], s0, s1, xv + 4 * t);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        float v = lab_warp_sum(acc[r]);
        if (n0 + r < N && lane == 0) y[n0 + r] = v;
    }
}
extern "C" __global__ void __launch_bounds__(256) q6p1(const __half* x, const unsigned char*, const unsigned char* ql, const unsigned char* qh, const unsigned char* sc, const unsigned char* dd, float* y, int K, int N) { lab_q6p<1>(x, ql, qh, sc, dd, y, K, N); }
extern "C" __global__ void __launch_bounds__(256) q6p2(const __half* x, const unsigned char*, const unsigned char* ql, const unsigned char* qh, const unsigned char* sc, const unsigned char* dd, float* y, int K, int N) { lab_q6p<2>(x, ql, qh, sc, dd, y, K, N); }
extern "C" __global__ void __launch_bounds__(256) q6p4(const __half* x, const unsigned char*, const unsigned char* ql, const unsigned char* qh, const unsigned char* sc, const unsigned char* dd, float* y, int K, int N) { lab_q6p<4>(x, ql, qh, sc, dd, y, K, N); }
