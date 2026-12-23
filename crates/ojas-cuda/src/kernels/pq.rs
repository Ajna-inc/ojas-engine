//! Matmuls over planar block-quantised weights (`crate::pq`) with integer activations.
//!
//! The weights keep the file's quantised values, scales and byte count; only the order of the
//! bytes differs (see `crate::pq`), so every format is decoded by the same few register
//! operations: nibbles by masks, fifth and sixth bits by one shift and mask per plane, the IQ4
//! codebook by byte permutes. Nothing is dequantised to f16.
//!
//! Activations are block fixed point, one scale per 32:
//!
//! * two planes (`pq_quant2*`): `x = s * (256 * hi + lo)`, 16 bits against the block's largest
//!   value (error at most `max / 65024`). One pass over the weights multiplies both planes, so
//!   decode costs no extra weight reads for it.
//! * one plane (`pq_quant1`): `x = s * q`, 8 bits (error at most `max / 254`), as a reference engine's
//!   `q8_1`. The prefill GEMM's single-pass mode.
//!
//! Products and the sum of each 32-block are exact integers; scales are applied in f32.
//!
//! | entry                | buffers                                                | scalars                         | launch |
//! |----------------------|--------------------------------------------------------|---------------------------------|--------|
//! | `pq_quant1`          | x, q8, meta                                            | n (values)                      | 1-D over n/32 |
//! | `pq_quant2`          | x, hi, lo, meta                                        | n                               | 1-D over n/32 |
//! | `pq_quant2m`         | x, hi, lo, meta_hi, meta_lo                            | n                               | 1-D over n/32 |
//! | `pq_gemv<R>_<fmt>`   | hi, lo, meta, nib, ext, hdr, dd, y                     | K, N, M, ldy, accum             | `[ceil(N/8)]`, 256 |
//! | `pq_gemm<BM>_<fmt>`  | q8, meta, nib, ext, hdr, dd, y                         | K, N, M, ldy, accum             | `[ceil(N/128), ceil(M/BM)]`, 256 (BM 128) or 128 (BM 64) |
//! | `pq_gemm64sk_<fmt>`  | as `pq_gemm64`, adds into y                            | K, N, M, ldy, accum (unused)    | `[ceil(N/128), ceil(M/64), nsplit]`, 128 |
//!
//! | `pq_rmsnorm_quant2`  | x, w, hi, lo, meta                                     | d, eps(f32)                     | `[M]`, 256 |
//! | `pq_swiglu_quant2`   | gate_up, hi, lo, meta                                  | ffn, M                          | 1-D over M * ffn / 32 |
//! | `pq_gate_quant2`     | attn, qfull, hi, lo, meta                              | hd, qdim, M                     | 1-D over M * qdim / 32 |
//! | `pq_gated_rmsnorm_quant2` | x, w, z, hi, lo, meta                             | hd, eps(f32), row stride        | `[heads, M]`, 32 |
//!
//! `meta` is `(s, s * sum(q))` per 32-block. `K % 256 == 0`. `pq_gemv<R>` takes up to `R` rows
//! of activations per weight pass and gives each row the same result as a one-row launch.
pub const BODY: &str = r#"
#define PQ_4K 0
#define PQ_5K 1
#define PQ_6K 2
#define PQ_XS 3
#define PQ_NL 4
#define PQ_80 5

// byte permute with the sign-replicating selector bit (prmt.b32)
__device__ __forceinline__ unsigned pq_prmt(unsigned a, unsigned b, unsigned s) {
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// Where a weight's planes start; see crate::pq for what each holds.
struct PqW { const unsigned char *nib, *ext, *hdr, *dd; };

// One 32-block of weights: fetch() reads its bytes into registers, words() gives the 32 signed
// bytes (word i = elements 4i..4i+3), scale() the factors: value = a0 * q (first 16) or
// a1 * q (last 16), minus-term c per unit of activation. HALVES: a0 != a1. OFFSET: c != 0.
template <int F> struct PqB {
    static constexpr bool HALVES = F == PQ_6K, OFFSET = F == PQ_4K || F == PQ_5K;
    uint4 q, q1, h; uint2 e; int j;
    __device__ __forceinline__ void fetch(const PqW& w, long long ib) {
        j = (int)(ib & 7);
        if constexpr (F == PQ_80) {
            q = __ldg((const uint4*)w.nib + 2 * ib); q1 = __ldg((const uint4*)w.nib + 2 * ib + 1);
            h.x = __ldg((const unsigned short*)w.hdr + ib);
        } else {
            q = __ldg((const uint4*)w.nib + ib);
        }
        if constexpr (F == PQ_4K || F == PQ_5K) h = __ldg((const uint4*)w.hdr + (ib >> 3));
        if constexpr (F == PQ_5K) e.x = __ldg((const unsigned*)w.ext + ib);
        if constexpr (F == PQ_6K) {
            e = __ldg((const uint2*)w.ext + ib);
            h.x = __ldg((const unsigned short*)w.hdr + ib);
            h.y = __ldg((const unsigned short*)w.dd + (ib >> 3));
        }
        if constexpr (F == PQ_XS) { uint2 t = __ldg((const uint2*)w.hdr + (ib >> 3)); h.x = t.x; h.y = t.y; }
        if constexpr (F == PQ_NL) h.x = __ldg((const unsigned short*)w.hdr + ib);
    }
    static __device__ __forceinline__ float hf(unsigned bits) {
        unsigned short s = (unsigned short)bits;
        return __half2float(*(const __half*)&s);
    }
    __device__ __forceinline__ void scale(float& a0, float& a1, float& c) const {
        c = 0.f;
        if constexpr (F == PQ_4K || F == PQ_5K) {
            const int jj = 8 * (j & 3);
            unsigned s, m;
            if (j < 4) { s = (h.y >> jj) & 63u; m = (h.z >> jj) & 63u; }
            else {
                s = ((h.w >> jj) & 15u) | (((h.y >> (jj + 6)) & 3u) << 4);
                m = ((h.w >> (jj + 4)) & 15u) | (((h.z >> (jj + 6)) & 3u) << 4);
            }
            a0 = a1 = hf(h.x) * (float)s;
            c = -hf(h.x >> 16) * (float)m;
        } else if constexpr (F == PQ_6K) {
            const float d = hf(h.y);
            a0 = d * (float)(int)(signed char)(h.x & 255u);
            a1 = d * (float)(int)(signed char)(h.x >> 8);
        } else if constexpr (F == PQ_XS) {
            const int ls = (int)(((h.y >> (4 * j)) & 15u) | (((h.x >> (16 + 2 * j)) & 3u) << 4)) - 32;
            a0 = a1 = hf(h.x) * (float)ls;
        } else {
            a0 = a1 = hf(h.x);
        }
    }
    __device__ __forceinline__ void words(unsigned* o) const {
        const unsigned u[4] = {q.x, q.y, q.z, q.w};
        if constexpr (F == PQ_80) {
            o[0] = q.x; o[1] = q.y; o[2] = q.z; o[3] = q.w; o[4] = q1.x; o[5] = q1.y; o[6] = q1.z; o[7] = q1.w;
        } else if constexpr (F == PQ_XS || F == PQ_NL) {
            // 16 signed levels in four registers; nibble k of `u` selects from the low or the
            // high eight by its low three bits, its top bit picks between the two
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned s = u[i] & 0x77777777u, t = u[i] << 4;
                unsigned r[2];
                #pragma unroll
                for (int p = 0; p < 2; p++) {
                    const unsigned sp = p ? s >> 16 : s;
                    const unsigned lo = pq_prmt(0xBFAD9881u, 0xF6EADDCFu, sp), hi = pq_prmt(0x26190D01u, 0x71594535u, sp);
                    const unsigned m = pq_prmt(u[i], t, p ? 0xBFAEu : 0x9D8Cu);
                    r[p] = (m & hi) | (~m & lo);
                }
                o[i] = pq_prmt(r[0], r[1], 0x6420u);
                o[4 + i] = pq_prmt(r[0], r[1], 0x7531u);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned lo = u[i] & 0x0F0F0F0Fu, hi = (u[i] >> 4) & 0x0F0F0F0Fu;
                if constexpr (F == PQ_5K) {
                    lo |= ((e.x >> i) & 0x01010101u) << 4;
                    hi |= ((e.x >> (4 + i)) & 0x01010101u) << 4;
                }
                if constexpr (F == PQ_6K) {
                    lo |= ((e.x >> (2 * i)) & 0x03030303u) << 4;
                    hi |= ((e.y >> (2 * i)) & 0x03030303u) << 4;
                    lo = (lo + 0x60606060u) ^ 0x80808080u;       // q - 32, per byte
                    hi = (hi + 0x60606060u) ^ 0x80808080u;
                }
                o[i] = lo; o[4 + i] = hi;
            }
        }
    }
};

// ---- activation quantisers: a thread takes one 32-block ------------------------------------
__device__ __forceinline__ float pq_load32(const float* x, float* v) {
    float mx = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const float4 f = *(const float4*)(x + 4 * i);
        v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
    return mx;
}
__device__ __forceinline__ void pq_put32(signed char* d, const unsigned* o) {
    *(uint4*)d = make_uint4(o[0], o[1], o[2], o[3]);
    *(uint4*)(d + 16) = make_uint4(o[4], o[5], o[6], o[7]);
}

extern "C" __global__ void pq_quant1(const float* x, signed char* q8, float2* meta, unsigned n) {
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 32 >= n) return;
    float v[32];
    const float mx = pq_load32(x + b * 32, v);
    const float s = mx / 127.f, inv = mx > 0.f ? 127.f / mx : 0.f;
    unsigned o[8]; int sum = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        o[i] = 0u;
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const int q = __float2int_rn(v[4 * i + e] * inv);
            sum += q;
            o[i] |= ((unsigned)q & 255u) << (8 * e);
        }
    }
    pq_put32(q8 + b * 32, o);
    meta[b] = make_float2(s, s * (float)sum);
}

// hi in [-127, 127], lo in [-128, 127]; returns the block's scale, its sums in sh, sl
__device__ __forceinline__ float pq_split(const float* v, float mx, unsigned* oh, unsigned* ol, int& sh, int& sl) {
    const float inv = mx > 0.f ? 32512.f / mx : 0.f;
    sh = 0; sl = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        oh[i] = 0u; ol[i] = 0u;
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const int q = __float2int_rn(v[4 * i + e] * inv);
            const int h = (q + 128) >> 8, l = q - (h << 8);
            sh += h; sl += l;
            oh[i] |= ((unsigned)h & 255u) << (8 * e);
            ol[i] |= ((unsigned)l & 255u) << (8 * e);
        }
    }
    return mx / 32512.f;
}

extern "C" __global__ void pq_quant2(const float* x, signed char* hi, signed char* lo, float2* meta, unsigned n) {
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 32 >= n) return;
    float v[32]; unsigned oh[8], ol[8]; int sh, sl;
    const float mx = pq_load32(x + b * 32, v), s = pq_split(v, mx, oh, ol, sh, sl);
    pq_put32(hi + b * 32, oh); pq_put32(lo + b * 32, ol);
    meta[b] = make_float2(s, s * (float)(sh * 256 + sl));
}

extern "C" __global__ void pq_quant2m(const float* x, signed char* hi, signed char* lo, float2* mh, float2* ml, unsigned n) {
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 32 >= n) return;
    float v[32]; unsigned oh[8], ol[8]; int sh, sl;
    const float mx = pq_load32(x + b * 32, v), s = pq_split(v, mx, oh, ol, sh, sl);
    pq_put32(hi + b * 32, oh); pq_put32(lo + b * 32, ol);
    mh[b] = make_float2(256.f * s, 256.f * s * (float)sh);
    ml[b] = make_float2(s, s * (float)sl);
}

// The producers of matmul inputs with pq_quant2 on their end: the same values, never written
// out as f32. Each keeps the arithmetic, order included, of the kernel it stands for.
__device__ __forceinline__ void pq_store2(const float* v, float mx, long long b, signed char* hi, signed char* lo, float2* meta) {
    unsigned oh[8], ol[8]; int sh, sl;
    const float s = pq_split(v, mx, oh, ol, sh, sl);
    pq_put32(hi + b * 32, oh); pq_put32(lo + b * 32, ol);
    meta[b] = make_float2(s, s * (float)(sh * 256 + sl));
}

// rmsnorm_m; grid M, block 256
extern "C" __global__ void pq_rmsnorm_quant2(const float* x, const float* w, signed char* hi, signed char* lo, float2* meta,
    int d, float eps) {
    const int m = blockIdx.x, lid = threadIdx.x, ts = blockDim.x, lane = lid & 31, nb = d >> 5;
    __shared__ float part[32];
    const float* xr = x + (long long)m * d;
    float s = 0.f;
    for (int i = lid; i < d; i += ts) { const float v = xr[i]; s += v * v; }
    s = warp_sum(s);
    if (lane == 0) part[lid >> 5] = s;
    __syncthreads();
    float tot = 0.f;
    for (int j = 0; j < (ts >> 5); j++) tot += part[j];
    const float inv = rsqrtf(tot / (float)d + eps);
    for (int b = lid; b < nb; b += ts) {
        float v[32], mx = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float4 a = *(const float4*)(xr + 32 * b + 4 * i), c = *(const float4*)(w + 32 * b + 4 * i);
            v[4 * i] = a.x * inv * c.x; v[4 * i + 1] = a.y * inv * c.y; v[4 * i + 2] = a.z * inv * c.z; v[4 * i + 3] = a.w * inv * c.w;
        }
        #pragma unroll
        for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(v[i]));
        pq_store2(v, mx, (long long)m * nb + b, hi, lo, meta);
    }
}

// q35_swiglu_rows; 1-D over M * ffn / 32
extern "C" __global__ void pq_swiglu_quant2(const float* gu, signed char* hi, signed char* lo, float2* meta, int ffn, int M) {
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = ffn >> 5;
    if (b >= (long long)M * nb) return;
    const float* g = gu + b / nb * 2 * ffn + b % nb * 32;
    float v[32], mx = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const float4 a = *(const float4*)(g + 4 * i), u = *(const float4*)(g + ffn + 4 * i);
        const float av[4] = {a.x, a.y, a.z, a.w}, uv[4] = {u.x, u.y, u.z, u.w};
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            v[4 * i + e] = (av[e] / (1.0f + expf(-av[e]))) * uv[e];
            mx = fmaxf(mx, fabsf(v[4 * i + e]));
        }
    }
    pq_store2(v, mx, b, hi, lo, meta);
}

// gate_mul_sigmoid; 1-D over M * qdim / 32
extern "C" __global__ void pq_gate_quant2(const float* attn, const float* qfull, signed char* hi, signed char* lo, float2* meta,
    int hd, int qdim, int M) {
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = qdim >> 5;
    if (b >= (long long)M * nb) return;
    const int m = (int)(b / nb), r = (int)(b % nb) * 32, h = r / hd;
    const float *a = attn + b * 32, *z = qfull + (long long)m * (2 * qdim) + h * 2 * hd + hd + r % hd;
    float v[32], mx = 0.f;
    #pragma unroll
    for (int i = 0; i < 32; i++) { v[i] = a[i] * (1.0f / (1.0f + expf(-z[i]))); mx = fmaxf(mx, fabsf(v[i])); }
    pq_store2(v, mx, b, hi, lo, meta);
}

// gated_rmsnorm for heads of whole 32-blocks; grid (heads, M), block 32
extern "C" __global__ void pq_gated_rmsnorm_quant2(const float* x, const float* w, const float* z, signed char* hi, signed char* lo,
    float2* meta, int hd, float eps, int rs) {
    const int lane = threadIdx.x;
    const long long base = (long long)blockIdx.y * rs + (long long)blockIdx.x * hd;
    float ss = 0.0f;
    for (int i = lane; i < hd; i += 32) { const float v = x[base + i]; ss += v * v; }
    ss = warp_all_sum(ss);
    const float inv = rsqrtf(ss / (float)hd + eps);
    for (int b = lane; b < (hd >> 5); b += 32) {
        float v[32], mx = 0.f;
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            const float zz = z[base + 32 * b + i], sz = zz / (1.0f + expf(-zz));
            v[i] = x[base + 32 * b + i] * inv * w[32 * b + i] * sz;
            mx = fmaxf(mx, fabsf(v[i]));
        }
        pq_store2(v, mx, (base >> 5) + b, hi, lo, meta);
    }
}

// y[m, 0..N) = 0 for M rows ldy apart
extern "C" __global__ void pq_zero_cols(float* y, int M, int N, int ldy) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long long)M * N) y[i / N * ldy + i % N] = 0.f;
}

// ---- pq_gemv: a warp per output row, a lane per 32-block of K, R rows of activations --------
template <int F, int R>
__device__ __forceinline__ void pq_gemv(const signed char* hi, const signed char* lo, const float2* meta,
    const PqW& w, float* y, int K, int N, int M, int ldy, int accum) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + warp, nb = K >> 5;
    if (n >= N) return;
    const long long row = (long long)n * nb;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    PqB<F> cur, nxt;
    int b = lane;
    if (b < nb) cur.fetch(w, row + b);
    for (; b < nb; b += 32) {
        const int b1 = b + 32;
        if (b1 < nb) nxt.fetch(w, row + b1);           // the next block's bytes are on their way
        unsigned o[8]; float a0, a1, c;
        cur.words(o);
        cur.scale(a0, a1, c);
        #pragma unroll
        for (int r = 0; r < R; r++) {
            if (R > 1 && r >= M) break;
            const long long at = (long long)r * K + 32 * b;
            const uint4 h0 = __ldg((const uint4*)(hi + at)), h1 = __ldg((const uint4*)(hi + at + 16));
            const uint4 l0 = __ldg((const uint4*)(lo + at)), l1 = __ldg((const uint4*)(lo + at + 16));
            const float2 m = __ldg(meta + (long long)r * nb + b);
            const unsigned xh[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            const unsigned xl[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
            int sh[2] = {0, 0}, sl[2] = {0, 0};
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const int p = PqB<F>::HALVES ? i >> 2 : 0;
                sh[p] = __dp4a((int)o[i], (int)xh[i], sh[p]);
                sl[p] = __dp4a((int)o[i], (int)xl[i], sl[p]);
            }
            float t = a0 * (float)(sh[0] * 256 + sl[0]);
            if (PqB<F>::HALVES) t = fmaf(a1, (float)(sh[1] * 256 + sl[1]), t);
            acc[r] = fmaf(m.x, t, acc[r]);
            if (PqB<F>::OFFSET) acc[r] = fmaf(c, m.y, acc[r]);
        }
        cur = nxt;
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        if (R > 1 && r >= M) break;
        const float s = warp_sum(acc[r]);
        if (lane == 0) { float* p = y + (long long)r * ldy + n; *p = accum ? *p + s : s; }
    }
}

// ---- pq_gemm: y[m, n] (+)= x[m, :] . W[n, :] on the int8 tensor cores -----------------------
// Tile BM tokens x 128 rows of W, K in steps of 64; a warp takes 32 rows of W x 64 tokens as
// 2 x 8 m16n8k32 products per 32-block (twice that when the block has two scales). Each product
// starts from the bits of 1.5 * 2^23, so its s32 result read as a float is that constant plus
// the exact sum (|sum| < 2^22) and one subtraction converts it. The step's weights are fetched
// into registers while the previous step's products run.
#define PQ_ST 20                                       // words per tile row: 64 B and 16 of padding
template <int F, int BM, bool ATOMIC>
__device__ __forceinline__ void pq_gemm(const signed char* q8, const float2* meta, const PqW& w, float* y,
    int K, int N, int M, int ldy, int accum, int kbeg, int kend) {
    constexpr int NW = BM / 16, NT = NW * 32, FPT = 256 / NT;
    __shared__ __align__(16) unsigned sW[128 * PQ_ST];
    __shared__ __align__(16) unsigned sX[BM * PQ_ST];
    __shared__ __align__(16) float2 sWs[2][128];
    __shared__ __align__(16) float2 sXs[2][BM];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, j2 = 2 * (lane & 3);
    const int n0 = blockIdx.x * 128, m0 = blockIdx.y * BM, nb = K >> 5;
    const int wn = (warp & 3) * 32, wm = (warp >> 2) * 64;
    PqB<F> wf[FPT];
    uint4 xf[2]; float2 mf;
    auto fetch = [&](int k) {
        #pragma unroll
        for (int f = 0; f < FPT; f++) {
            const int it = tid + f * NT;
            wf[f].fetch(w, (long long)min(n0 + (it >> 1), N - 1) * nb + (k >> 5) + (it & 1));
        }
        #pragma unroll
        for (int f = 0; f < 2; f++) {
            const int it = tid + f * NT, m = m0 + (it >> 2);
            xf[f] = m < M ? *(const uint4*)(q8 + (long long)m * K + k + 16 * (it & 3)) : make_uint4(0u, 0u, 0u, 0u);
        }
        const int m = m0 + (tid >> 1);
        mf = m < M ? meta[(long long)m * nb + (k >> 5) + (tid & 1)] : make_float2(0.f, 0.f);
    };
    auto put = [&]() {
        #pragma unroll
        for (int f = 0; f < FPT; f++) {
            const int it = tid + f * NT;
            unsigned o[8]; float a0, a1, c;
            wf[f].words(o);
            wf[f].scale(a0, a1, c);
            uint4* d = (uint4*)(sW + (it >> 1) * PQ_ST + 8 * (it & 1));
            d[0] = make_uint4(o[0], o[1], o[2], o[3]);
            d[1] = make_uint4(o[4], o[5], o[6], o[7]);
            sWs[it & 1][it >> 1] = make_float2(a0, PqB<F>::HALVES ? a1 : c);
        }
        #pragma unroll
        for (int f = 0; f < 2; f++) {
            const int it = tid + f * NT;
            *(uint4*)(sX + (it >> 2) * PQ_ST + 4 * (it & 3)) = xf[f];
        }
        sXs[tid & 1][tid >> 1] = mf;
    };
    float acc[2][8][4];
    #pragma unroll
    for (int a = 0; a < 2; a++)
        #pragma unroll
        for (int b = 0; b < 8; b++)
            #pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
    const bool live = m0 + wm < M;
    auto compute = [&]() {
        if (!live) return;
        #pragma unroll
        for (int bk = 0; bk < 2; bk++) {
            unsigned a[2][4]; float2 ws[2][2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const unsigned* ap = sW + (wn + mi * 16 + (lane & 15)) * PQ_ST + bk * 8 + (lane >> 4) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"((unsigned)__cvta_generic_to_shared(ap)));
                ws[mi][0] = sWs[bk][wn + mi * 16 + g];
                ws[mi][1] = sWs[bk][wn + mi * 16 + 8 + g];
            }
            #pragma unroll
            for (int t2 = 0; t2 < 8; t2 += 2) {
                unsigned b[2][2];
                const unsigned* bp = sX + (wm + t2 * 8 + (lane >> 4) * 8 + (lane & 7)) * PQ_ST + bk * 8 + ((lane >> 3) & 1) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b[0][0]), "=r"(b[0][1]), "=r"(b[1][0]), "=r"(b[1][1]) : "r"((unsigned)__cvta_generic_to_shared(bp)));
                #pragma unroll
                for (int t = 0; t < 2; t++) {
                    const float4 xs = *(const float4*)&sXs[bk][wm + (t2 + t) * 8 + j2];
                    #pragma unroll
                    for (int mi = 0; mi < 2; mi++)
                        #pragma unroll
                        for (int hv = 0; hv < (PqB<F>::HALVES ? 2 : 1); hv++) {
                            int d[4] = {0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000};
                            const unsigned a0 = hv == 1 ? 0u : a[mi][0], a1 = hv == 1 ? 0u : a[mi][1];
                            const unsigned a2 = PqB<F>::HALVES && hv == 0 ? 0u : a[mi][2], a3 = PqB<F>::HALVES && hv == 0 ? 0u : a[mi][3];
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[t][0]), "r"(b[t][1]));
                            #pragma unroll
                            for (int c = 0; c < 4; c++) {
                                const float v = __int_as_float(d[c]) - 12582912.f;
                                const float2 s = ws[mi][c >> 1];
                                const float xsc = (c & 1) ? xs.z : xs.x, xsm = (c & 1) ? xs.w : xs.y;
                                acc[mi][t2 + t][c] = fmaf((hv ? s.y : s.x) * v, xsc, acc[mi][t2 + t][c]);
                                if (PqB<F>::OFFSET) acc[mi][t2 + t][c] = fmaf(s.y, xsm, acc[mi][t2 + t][c]);
                            }
                        }
                }
            }
        }
    };
    fetch(kbeg);
    for (int k = kbeg; k < kend; k += 64) {
        put();
        __syncthreads();
        if (k + 64 < kend) fetch(k + 64);
        compute();
        __syncthreads();
    }
    if (!live) return;
    #pragma unroll
    for (int t = 0; t < 8; t++)
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            const int m = m0 + wm + t * 8 + j2 + (c & 1);
            if (m >= M) continue;
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int n = n0 + wn + mi * 16 + (c >> 1) * 8 + g;
                if (n >= N) continue;
                float* p = y + (long long)m * ldy + n;
                const float v = acc[mi][t][c];
                if (ATOMIC) atomicAdd(p, v);
                else *p = accum ? *p + v : v;
            }
        }
}

#define PQ_WARGS const unsigned char* nib, const unsigned char* ext, const unsigned char* hdr, const unsigned char* dd
#define PQ_GEMV(NAME, F, R) \
extern "C" __global__ void __launch_bounds__(256) NAME(const signed char* hi, const signed char* lo, const float2* meta, \
    PQ_WARGS, float* y, int K, int N, int M, int ldy, int accum) { \
    const PqW w = {nib, ext, hdr, dd}; \
    pq_gemv<F, R>(hi, lo, meta, w, y, K, N, M, ldy, accum); \
}
#define PQ_GEMM(NAME, F, BM) \
extern "C" __global__ void __launch_bounds__(BM * 2, 256 / BM) NAME(const signed char* q8, const float2* meta, \
    PQ_WARGS, float* y, int K, int N, int M, int ldy, int accum) { \
    const PqW w = {nib, ext, hdr, dd}; \
    pq_gemm<F, BM, false>(q8, meta, w, y, K, N, M, ldy, accum, 0, K); \
}
#define PQ_GEMM_SK(NAME, F) \
extern "C" __global__ void __launch_bounds__(128, 4) NAME(const signed char* q8, const float2* meta, \
    PQ_WARGS, float* y, int K, int N, int M, int ldy, int accum) { \
    const PqW w = {nib, ext, hdr, dd}; \
    const int ns = gridDim.z, z = blockIdx.z, per = (K / ns) / 64 * 64; \
    pq_gemm<F, 64, true>(q8, meta, w, y, K, N, M, ldy, 1, z * per, z + 1 == ns ? K : (z + 1) * per); \
}
#define PQ_ALL(T, F) PQ_GEMV(pq_gemv1_##T, F, 1) PQ_GEMV(pq_gemv2_##T, F, 2) PQ_GEMV(pq_gemv4_##T, F, 4) PQ_GEMV(pq_gemv8_##T, F, 8) \
    PQ_GEMM(pq_gemm128_##T, F, 128) PQ_GEMM(pq_gemm64_##T, F, 64) PQ_GEMM_SK(pq_gemm64sk_##T, F)
PQ_ALL(q4k, PQ_4K)
PQ_ALL(q5k, PQ_5K)
PQ_ALL(q6k, PQ_6K)
PQ_ALL(iq4xs, PQ_XS)
PQ_ALL(iq4nl, PQ_NL)
PQ_ALL(q80, PQ_80)
"#;

macro_rules! names {
    ($($t:literal),*) => { &["pq_quant1", "pq_quant2", "pq_quant2m", "pq_zero_cols",
        "pq_rmsnorm_quant2", "pq_swiglu_quant2", "pq_gate_quant2", "pq_gated_rmsnorm_quant2",
        $(concat!("pq_gemv1_", $t), concat!("pq_gemv2_", $t), concat!("pq_gemv4_", $t), concat!("pq_gemv8_", $t),
          concat!("pq_gemm128_", $t), concat!("pq_gemm64_", $t), concat!("pq_gemm64sk_", $t)),*] };
}
pub const NAMES: &[&str] = names!("q4k", "q5k", "q6k", "iq4xs", "iq4nl", "q80");
