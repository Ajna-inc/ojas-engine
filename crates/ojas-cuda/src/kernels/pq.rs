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
//! * one plane (`pq_quant1`): `x = s * q`, 8 bits (error at most `max / 254`), as the usual
//!   `q8_1`. The prefill GEMM's single-pass mode.
//!
//! Products and the sum of each 32-block are exact integers; scales are applied in f32.
//!
//! | entry                | buffers                                                | scalars                         | launch |
//! |----------------------|--------------------------------------------------------|---------------------------------|--------|
//! | `pq_quant1`          | x, q8, meta                                            | n (values)                      | 1-D over n/32 |
//! | `pq_quant2`          | x, hi, lo, meta                                        | n                               | 1-D over n/32 |
//! | `pq_quant2_ring`     | ring, ctl, hi, lo, meta                                | wide, ring rows, M              | 1-D over M * wide/32 |
//! | `pq_gemv<R>_<fmt>`   | hi, lo, meta, nib, ext, hdr, dd, y                     | K, N, M, ldy, accum             | `[ceil(N/8)]`, 256 |
//! | `pq_gemm<BM>_<fmt>`  | q8, meta, nib, ext, hdr, dd, y                         | K, N, M, ldy, accum             | `[ceil(M/BM), ceil(N/128)]`, 256 |
//! | `pq_gemm*w_<fmt>`    | hi, lo, then as the one-plane form                     | as the one-plane form           | as the one-plane form |
//! | `pq_gemm128t_<fmt>` | as `pq_gemm128`, for two blocks an SM                    | K, N, M, ldy, accum             | `[ceil(M/128), ceil(N/128)]`, 128 |
//! | `pq_gemm_glu<P>_<fmt>` | hi, lo, meta, nib, ext, hdr, dd, out hi, lo, meta  | K, N (gate's and up's rows, N/2 a multiple of 64), M | `[ceil(M/128), N/128]`, 128 |
//! | `pq_gemm64p_<fmt>`  | as `pq_gemm64`, y is `[nsplit, M, N]`: a part of K each | K, N, M, ldy, accum (both unused) | `[ceil(M/64), ceil(N/128), nsplit]`, 256 |
//! | `pq_sum_parts`       | part, y                                                | N, M, ldy, accum, nsplit        | 1-D over M * N |
//!
//! | `pq_rmsnorm_quant2`  | x, w, hi, lo, meta                                     | d, eps(f32)                     | `[M]`, 256 |
//! | `pq_swiglu_quant2`   | gate_up, hi, lo, meta                                  | ffn, M                          | 1-D over M * ffn / 32, 256 a block of 256 threads, 32 a block of 128 |
//! | `pq_gate_quant2`     | attn, qfull, hi, lo, meta                              | hd, qdim, M                     | as the last |
//! | `pq_gated_rmsnorm_quant2` | x, w, z, hi, lo, meta                             | hd, eps(f32), row strides of x (heads * hd) and z, M | `[ceil(M heads/8)]`, 256 |
//!
//! The last four also as `_quant1`, with the same arguments and `lo` unused.
//!
//! `meta` is `s` and `s * sum(q)` per 32-block, eight of each at a time. `K % 256 == 0`. `pq_gemv<R>` takes up to `R` rows
//! of activations per weight pass and gives each row the same result as a one-row launch.
/// The parts of the source with which other families quantise what they make.
pub fn quantisers() -> String {
    use super::part;
    [part(BODY, "// The two factors of block b", "// ---- activation quantisers"),
     part(BODY, "template <int P>\n__device__ __forceinline__ void pq_store_quad", "// rmsnorm_m; grid M")].join("\n")
}

pub const BODY: &str = r#"
// PQ-BUILD-39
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

// how weights are read; the few-row families say otherwise for some cards
#ifndef PQ_LD
#define PQ_LD __ldg
#endif
// One 32-block of weights: fetch() reads its bytes into registers, words() gives the 32 signed
// bytes (word i = elements 4i..4i+3), scale() the factors: value = a0 * q (first 16) or
// a1 * q (last 16), minus-term c per unit of activation. HALVES: a0 != a1. OFFSET: c != 0.
template <int F> struct PqB {
    static constexpr bool HALVES = F == PQ_6K, OFFSET = F == PQ_4K || F == PQ_5K;
    uint4 q, q1, h; uint2 e; int j;
    // The parts that are block ib's own, and those that eight blocks share.
    __device__ __forceinline__ void fetch_block(const PqW& w, long long ib) {
        j = (int)(ib & 7);
        if constexpr (F == PQ_80) {
            q = PQ_LD((const uint4*)w.nib + 2 * ib); q1 = PQ_LD((const uint4*)w.nib + 2 * ib + 1);
            h.x = PQ_LD((const unsigned short*)w.hdr + ib);
        } else {
            q = PQ_LD((const uint4*)w.nib + ib);
        }
        if constexpr (F == PQ_5K) e.x = PQ_LD((const unsigned*)w.ext + ib);
        if constexpr (F == PQ_6K) {
            e = PQ_LD((const uint2*)w.ext + ib);
            h.x = PQ_LD((const unsigned short*)w.hdr + ib);
        }
        if constexpr (F == PQ_NL) h.x = PQ_LD((const unsigned short*)w.hdr + ib);
    }
    __device__ __forceinline__ void fetch_super(const PqW& w, long long isb) {
        if constexpr (F == PQ_4K || F == PQ_5K) h = PQ_LD((const uint4*)w.hdr + isb);
        if constexpr (F == PQ_6K) h.y = PQ_LD((const unsigned short*)w.dd + isb);
        if constexpr (F == PQ_XS) { uint2 t = PQ_LD((const uint2*)w.hdr + isb); h.x = t.x; h.y = t.y; }
    }
    __device__ __forceinline__ void fetch(const PqW& w, long long ib) { fetch_block(w, ib); fetch_super(w, ib >> 3); }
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
    // The minus-terms of superblock isb's eight blocks (OFFSET formats).
    static __device__ __forceinline__ void minima(const PqW& w, long long isb, float* c) {
        if constexpr (OFFSET) minima(__ldg((const uint4*)w.hdr + isb), c);
    }
    static __device__ __forceinline__ void minima(const uint4& h, float* c) {
        if constexpr (OFFSET) {
            const float d = -hf(h.x >> 16);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const int jj = 8 * (j & 3);
                c[j] = d * (float)(j < 4 ? (h.z >> jj) & 63u : ((h.w >> (jj + 4)) & 15u) | (((h.z >> (jj + 6)) & 3u) << 4));
            }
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

// The two factors of block b: eight scales, then eight scale * sum(q), per 256 activations, so
// that the GEMMs, which take them at different times, read half of the bytes each time.
__device__ __forceinline__ float* pq_factors(float2* meta, long long b) { return (float*)meta + 2 * (b & ~7LL) + (b & 7); }
__device__ __forceinline__ const float* pq_factors(const float2* meta, long long b) { return (const float*)meta + 2 * (b & ~7LL) + (b & 7); }
__device__ __forceinline__ void pq_put_factors(float2* meta, long long b, float s, float xs) {
    float* f = pq_factors(meta, b);
    f[0] = s; f[8] = xs;
}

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

__device__ __forceinline__ void pq_store1(const float* v, float mx, long long b, signed char* q8, float2* meta) {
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
    pq_put_factors(meta, b, s, s * (float)sum);
}

extern "C" __global__ void pq_quant1(const float* x, signed char* q8, float2* meta, unsigned n) {
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 32 >= n) return;
    float v[32];
    const float mx = pq_load32(x + b * 32, v);
    pq_store1(v, mx, b, q8, meta);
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
    pq_put_factors(meta, b, s, s * (float)(sh * 256 + sl));
}

// pq_quant2 of M rows of `wide` values from row ctl[0] of a ring of `rows` rows. The place comes
// from the device, so a recorded step can hold this launch.
extern "C" __global__ void pq_quant2_ring(const float* ring, const unsigned* ctl, signed char* hi, signed char* lo, float2* meta,
    unsigned wide, unsigned rows, unsigned M) {
    const unsigned b = blockIdx.x * blockDim.x + threadIdx.x, nb = wide / 32u;
    if (b >= M * nb) return;
    const float* x = ring + (size_t)((ctl[0] + b / nb) % rows) * wide + (b % nb) * 32u;
    float v[32]; unsigned oh[8], ol[8]; int sh, sl;
    const float mx = pq_load32(x, v), s = pq_split(v, mx, oh, ol, sh, sl);
    pq_put32(hi + b * 32, oh); pq_put32(lo + b * 32, ol);
    pq_put_factors(meta, b, s, s * (float)(sh * 256 + sl));
}

// The producers of matmul inputs with pq_quant1 or pq_quant2 on their end (P planes): the same
// values, never written out as f32. Each keeps the arithmetic, order included, of the kernel it
// stands for. A lane takes four neighbouring values, eight lanes a 32-block, so that a warp's
// loads are whole cache lines: a thread a block touches 32 lines with every load.
// `v`: the lane's values of block b (0 where `in` is false; nothing is written there).
template <int P>
__device__ __forceinline__ void pq_store_quad(const float* v, bool in, long long b, signed char* hi, signed char* lo, float2* meta) {
    const int e8 = threadIdx.x & 7;
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int x = 1; x < 8; x += x) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
    const float top = P == 1 ? 127.f : 32512.f, inv = mx > 0.f ? top / mx : 0.f, s = mx / top;
    unsigned oh = 0u, ol = 0u; int sum = 0;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
        const int q = __float2int_rn(v[e] * inv), h = P == 1 ? q : (q + 128) >> 8;
        sum += q;
        oh |= ((unsigned)h & 255u) << (8 * e);
        ol |= ((unsigned)(q - (h << 8)) & 255u) << (8 * e);
    }
    #pragma unroll
    for (int x = 1; x < 8; x += x) sum += __shfl_xor_sync(0xffffffffu, sum, x);
    if (!in) return;
    ((unsigned*)(hi + b * 32))[e8] = oh;
    if (P == 2) ((unsigned*)(lo + b * 32))[e8] = ol;
    if (e8 == 0) pq_put_factors(meta, b, s, s * (float)sum);
}

// rmsnorm_m; grid M, block 256
template <int P>
__device__ __forceinline__ void pq_rmsnorm_q(const float* x, const float* w, signed char* hi, signed char* lo, float2* meta,
    int d, float eps) {
    const int m = blockIdx.x, lid = threadIdx.x, ts = blockDim.x, lane = lid & 31, nb = d >> 5;
    __shared__ float part[32];
    const float* xr = x + (long long)m * d;
    float s = 0.f;
    // ten loads under way at a time: one after another they are most of a short launch
    #pragma unroll 1
    for (int i0 = lid; i0 < d; i0 += 10 * ts) {
        float v[10];
        #pragma unroll
        for (int u = 0; u < 10; u++) v[u] = i0 + u * ts < d ? xr[i0 + u * ts] : 0.f;
        #pragma unroll
        for (int u = 0; u < 10; u++) s += v[u] * v[u];
    }
    s = warp_sum(s);
    if (lane == 0) part[lid >> 5] = s;
    __syncthreads();
    float tot = 0.f;
    for (int j = 0; j < (ts >> 5); j++) tot += part[j];
    const float inv = rsqrtf(tot / (float)d + eps);
    // five fours a thread are a row of 5120
    #pragma unroll 1
    for (int q0 = 0; q0 < 8 * nb; q0 += 5 * ts) {
        float4 a[5], c[5];
        #pragma unroll
        for (int u = 0; u < 5; u++) {
            const int q = q0 + u * ts + lid; const bool in = q < 8 * nb;
            a[u] = in ? ((const float4*)xr)[q] : make_float4(0.f, 0.f, 0.f, 0.f);
            c[u] = in ? ((const float4*)w)[q] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        #pragma unroll
        for (int u = 0; u < 5; u++) {
            const int q = q0 + u * ts + lid;
            const float v[4] = {a[u].x * inv * c[u].x, a[u].y * inv * c[u].y, a[u].z * inv * c[u].z, a[u].w * inv * c[u].w};
            pq_store_quad<P>(v, q < 8 * nb, (long long)m * nb + (q >> 3), hi, lo, meta);
        }
    }
}

// q35_swiglu_rows; 1-D over M * ffn / 32
template <int P>
__device__ __forceinline__ void pq_swiglu_q(const float* gu, signed char* hi, signed char* lo, float2* meta, int ffn, int M) {
    const unsigned nb = ffn >> 5, n = (unsigned)M * nb;
    const unsigned nf = blockDim.x == 256 ? 8 : 2;      // fours a thread; the short blocks are for few rows
    float4 a[8], c[8];
    #pragma unroll
    for (unsigned f = 0; f < 8; f++) {
        if (f >= nf) break;
        const unsigned q = (nf * blockIdx.x + f) * blockDim.x + threadIdx.x, b = q >> 3;
        const float* g = gu + (long long)(b / nb) * 2 * ffn + (b % nb) * 32 + 4 * (q & 7);
        a[f] = b < n ? *(const float4*)g : make_float4(0.f, 0.f, 0.f, 0.f);
        c[f] = b < n ? *(const float4*)(g + ffn) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    #pragma unroll
    for (unsigned f = 0; f < 8; f++) {
        if (f >= nf) break;
        const unsigned b = ((nf * blockIdx.x + f) * blockDim.x + threadIdx.x) >> 3;
        const float av[4] = {a[f].x, a[f].y, a[f].z, a[f].w}, uv[4] = {c[f].x, c[f].y, c[f].z, c[f].w};
        float v[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) v[e] = (av[e] / (1.0f + expf(-av[e]))) * uv[e];
        pq_store_quad<P>(v, b < n, b, hi, lo, meta);
    }
}

// gate_mul_sigmoid; 1-D over M * qdim / 32
template <int P>
__device__ __forceinline__ void pq_gate_q(const float* attn, const float* qfull, signed char* hi, signed char* lo, float2* meta,
    int hd, int qdim, int M) {
    const unsigned nb = qdim >> 5, n = (unsigned)M * nb;
    const unsigned nf = blockDim.x == 256 ? 8 : 2;
    float4 a[8], z[8];
    #pragma unroll
    for (unsigned f = 0; f < 8; f++) {
        if (f >= nf) break;
        const unsigned q = (nf * blockIdx.x + f) * blockDim.x + threadIdx.x, b = q >> 3;
        const unsigned m = b / nb, r = (b % nb) * 32, h = r / hd;
        a[f] = b < n ? ((const float4*)attn)[q] : make_float4(0.f, 0.f, 0.f, 0.f);
        z[f] = b < n ? *(const float4*)(qfull + (long long)m * (2 * qdim) + h * 2 * hd + hd + r % hd + 4 * (q & 7)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    #pragma unroll
    for (unsigned f = 0; f < 8; f++) {
        if (f >= nf) break;
        const unsigned b = ((nf * blockIdx.x + f) * blockDim.x + threadIdx.x) >> 3;
        const float av[4] = {a[f].x, a[f].y, a[f].z, a[f].w}, zv[4] = {z[f].x, z[f].y, z[f].z, z[f].w};
        float v[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) v[e] = av[e] * (1.0f / (1.0f + expf(-zv[e])));
        pq_store_quad<P>(v, b < n, b, hi, lo, meta);
    }
}

// gated_rmsnorm for heads of whole 32-blocks, the gate in rows zs apart (any zs); a warp a head,
// 1-D over M * heads / 8, block 256
template <int P>
__device__ __forceinline__ void pq_gated_rmsnorm_q(const float* x, const float* w, const float* z, signed char* hi, signed char* lo,
    float2* meta, int hd, float eps, int rs, int zs, int M) {
    const int lane = threadIdx.x & 31, heads = rs / hd, unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int m = unit / heads, h = unit % heads;
    if (m >= M) return;
    const long long base = (long long)m * rs + (long long)h * hd;
    z += (long long)m * zs + (long long)h * hd;
    float ss = 0.0f;
    for (int i = lane; i < hd; i += 32) { const float v = x[base + i]; ss += v * v; }
    ss = warp_all_sum(ss);
    const float inv = rsqrtf(ss / (float)hd + eps);
    for (int q = lane; q < ((hd + 127) & ~127) >> 2; q += 32) {
        const bool in = 4 * q < hd;
        float v[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const float zz = in ? z[4 * q + e] : 0.f, sz = zz / (1.0f + expf(-zz));
            v[e] = in ? x[base + 4 * q + e] * inv * w[4 * q + e] * sz : 0.f;
        }
        pq_store_quad<P>(v, in, (base >> 5) + (q >> 3), hi, lo, meta);
    }
}

extern "C" __global__ void pq_rmsnorm_quant1(const float* x, const float* w, signed char* hi, signed char* lo, float2* meta, int d, float eps) { pq_rmsnorm_q<1>(x, w, hi, lo, meta, d, eps); }
extern "C" __global__ void pq_rmsnorm_quant2(const float* x, const float* w, signed char* hi, signed char* lo, float2* meta, int d, float eps) { pq_rmsnorm_q<2>(x, w, hi, lo, meta, d, eps); }
extern "C" __global__ void pq_swiglu_quant1(const float* gu, signed char* hi, signed char* lo, float2* meta, int ffn, int M) { pq_swiglu_q<1>(gu, hi, lo, meta, ffn, M); }
extern "C" __global__ void pq_swiglu_quant2(const float* gu, signed char* hi, signed char* lo, float2* meta, int ffn, int M) { pq_swiglu_q<2>(gu, hi, lo, meta, ffn, M); }
extern "C" __global__ void pq_gate_quant1(const float* attn, const float* qfull, signed char* hi, signed char* lo, float2* meta, int hd, int qdim, int M) { pq_gate_q<1>(attn, qfull, hi, lo, meta, hd, qdim, M); }
extern "C" __global__ void pq_gate_quant2(const float* attn, const float* qfull, signed char* hi, signed char* lo, float2* meta, int hd, int qdim, int M) { pq_gate_q<2>(attn, qfull, hi, lo, meta, hd, qdim, M); }
extern "C" __global__ void pq_gated_rmsnorm_quant1(const float* x, const float* w, const float* z, signed char* hi, signed char* lo, float2* meta, int hd, float eps, int rs, int zs, int M) { pq_gated_rmsnorm_q<1>(x, w, z, hi, lo, meta, hd, eps, rs, zs, M); }
extern "C" __global__ void pq_gated_rmsnorm_quant2(const float* x, const float* w, const float* z, signed char* hi, signed char* lo, float2* meta, int hd, float eps, int rs, int zs, int M) { pq_gated_rmsnorm_q<2>(x, w, z, hi, lo, meta, hd, eps, rs, zs, M); }

// y[m, 0..N) = 0 for M rows ldy apart
// y[m, n] (+)= the sum over ns parts of part[z, m, n], in their order
extern "C" __global__ void pq_sum_parts(const float* part, float* y, int N, int M, int ldy, int accum, int ns) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    float v = 0.f;
    for (int z = 0; z < ns; z++) v += part[(long long)z * M * N + i];
    float* p = y + (long long)(i / N) * ldy + i % N;
    *p = accum ? *p + v : v;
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
            const float* f = pq_factors(meta, b) + 2LL * r * nb;
            const float2 m = make_float2(__ldg(f), __ldg(f + 8));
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
// Tile BM tokens x 128 rows of W, K in steps of 64; a warp takes 32 rows of W x 8 TW tokens as
// 2 x TW m16n8k32 products per 32-block (twice that when the block has two scales). A product
// starts from the bits of B = 1.5 * 2^23, so its s32 result read as a float is B + v, v the exact
// sum (|v| < 2^22), and one multiply-add with -B s gives s v rounded once: s has at most 19
// significant bits, so B s is exact. With two planes the high one starts 3 * 2^14 lower, which
// makes 256 times its bias plus the low one's 3 * 2^30, again exact times s.
// Blocks count over the tokens first: those that share a tile of W run together and find it in L2.
// With one plane the tiles are double buffered: a step is unpacked into one buffer while the
// other is multiplied, one barrier a step. A tile row is 64 bytes of values, then its scales.
#define PQ_ST 20                                       // words per tile row: 64 B, scales in the other 16
#ifndef PQ_TW
#define PQ_TW 8                                        // token octets a warp takes in the 128-token tile
#endif
#define PQ_B 12582912.f
// Where part z of ns of the K columns starts: whole superblocks, all K at z = ns.
__device__ __forceinline__ int pq_part(int K, int ns, int z) { return z == ns ? K : (int)((long long)K * z / ns) & ~255; }

template <int F, int BM, int P>
__device__ __forceinline__ void pq_gemm(const signed char* q8, const signed char* ql, const float2* meta, const PqW& w, float* y,
    int K, int N, int M, int ldy, int accum, int kbeg, int kend) {
    constexpr int TW = BM == 128 ? PQ_TW : 4, NW = BM / (2 * TW), NT = NW * 32, FPT = NT > 256 ? 1 : 256 / NT, XPT = BM * 4 / NT;
    constexpr int NB = P == 1 ? 2 : 1, MT0 = NT >= 512 ? 256 : 0;      // the threads after the weights' take the scales
    constexpr bool HALVES = PqB<F>::HALVES, OFFSET = PqB<F>::OFFSET;
    __shared__ __align__(16) unsigned sW[OFFSET ? 2 : NB][128 * PQ_ST];     // the minimum terms use two
    __shared__ __align__(16) unsigned sX[NB][P][BM * PQ_ST];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, j2 = 2 * (lane & 3);
    const int n0 = blockIdx.y * 128, m0 = blockIdx.x * BM, nb = K >> 5;
    const int wn = (warp & 3) * 32, wm = (warp >> 2) * 8 * TW;
    PqB<F> wf[FPT];
    uint4 xf[P][XPT]; float mf;
    const int mt = tid - MT0, mm = m0 + (mt >> 1);     // block mt & 1 of token mm
    const bool mine = mt >= 0 && mt < 2 * BM;
    auto fetch = [&](int k) {
        #pragma unroll
        for (int f = 0; f < FPT; f++) {
            const int it = tid + f * NT;
            if (it < 256) wf[f].fetch(w, (long long)min(n0 + (it >> 1), N - 1) * nb + (k >> 5) + (it & 1));
        }
        #pragma unroll
        for (int f = 0; f < XPT; f++) {
            const int it = tid + f * NT, m = m0 + (it >> 2);
            const long long at = (long long)m * K + k + 16 * (it & 3);
            xf[0][f] = m < M ? *(const uint4*)(q8 + at) : make_uint4(0u, 0u, 0u, 0u);
            if (P == 2) xf[P - 1][f] = m < M ? *(const uint4*)(ql + at) : make_uint4(0u, 0u, 0u, 0u);
        }
        mf = mine && mm < M ? *pq_factors(meta, (long long)mm * nb + (k >> 5) + (mt & 1)) : 0.f;
    };
    auto put = [&](int u) {
        #pragma unroll
        for (int f = 0; f < FPT; f++) {
            const int it = tid + f * NT;
            if (it >= 256) break;
            unsigned o[8]; float a0, a1, c;
            wf[f].words(o);
            wf[f].scale(a0, a1, c);
            unsigned* r = sW[u] + (it >> 1) * PQ_ST;
            uint4* d = (uint4*)(r + 8 * (it & 1));
            d[0] = make_uint4(o[0], o[1], o[2], o[3]);
            d[1] = make_uint4(o[4], o[5], o[6], o[7]);
            ((float*)r)[16 + (it & 1)] = a0;
            if (HALVES) ((float*)r)[18 + (it & 1)] = a1;
        }
        #pragma unroll
        for (int f = 0; f < XPT; f++) {
            const int it = tid + f * NT;
            #pragma unroll
            for (int p = 0; p < P; p++) *(uint4*)(sX[u][p] + (it >> 2) * PQ_ST + 4 * (it & 3)) = xf[p][f];
        }
        if (mine) {
            float* r = (float*)(sX[u][0] + (mt >> 1) * PQ_ST);
            r[16 + (mt & 1)] = mf;
        }
    };
    float acc[2][TW][4];
    #pragma unroll
    for (int i = 0; i < 8 * TW; i++) acc[i / (4 * TW)][(i >> 2) % TW][i & 3] = 0.f;
    const bool live = m0 + wm < M;
    const int bias[2] = {P == 2 ? 0x4B400000 - (3 << 14) : 0x4B400000, 0x4B400000};
    auto compute = [&](int u) {
        if (!live) return;
        const float* fW = (const float*)sW[u] + wn * PQ_ST;
        const float* fX = (const float*)sX[u][0] + wm * PQ_ST;
        #pragma unroll
        for (int bk = 0; bk < 2; bk++) {
            unsigned a[2][4]; float s0[2][2], s1[2][2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const unsigned* ap = sW[u] + (wn + mi * 16 + (lane & 15)) * PQ_ST + bk * 8 + (lane >> 4) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"((unsigned)__cvta_generic_to_shared(ap)));
                #pragma unroll
                for (int r = 0; r < 2; r++) {
                    const float* p = fW + (mi * 16 + r * 8 + g) * PQ_ST + 16 + bk;
                    s0[mi][r] = p[0];
                    if (HALVES) s1[mi][r] = p[2];
                }
            }
            #pragma unroll
            for (int t2 = 0; t2 < TW; t2 += 2) {
                unsigned bs[P][2][2];
                #pragma unroll
                for (int p = 0; p < P; p++) {
                    unsigned (&b)[2][2] = bs[p];
                    const unsigned* bp = sX[u][p] + (wm + t2 * 8 + (lane >> 4) * 8 + (lane & 7)) * PQ_ST + bk * 8 + ((lane >> 3) & 1) * 4;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b[0][0]), "=r"(b[0][1]), "=r"(b[1][0]), "=r"(b[1][1]) : "r"((unsigned)__cvta_generic_to_shared(bp)));
                }
                #pragma unroll
                for (int t = 0; t < 2; t++) {
                    float xs[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        xs[e] = fX[((t2 + t) * 8 + j2 + e) * PQ_ST + 16 + bk];
                    }
                    #pragma unroll
                    for (int mi = 0; mi < 2; mi++) {
                        float v[2][4];
                        #pragma unroll
                        for (int hv = 0; hv < (HALVES ? 2 : 1); hv++)
                            #pragma unroll
                            for (int p = 0; p < P; p++) {
                                const unsigned a0 = hv ? 0u : a[mi][0], a1 = hv ? 0u : a[mi][1];
                                const unsigned a2 = HALVES && !hv ? 0u : a[mi][2], a3 = HALVES && !hv ? 0u : a[mi][3];
                                int d[4];
                                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                                    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bs[p][t][0]), "r"(bs[p][t][1]), "r"(bias[p]));
                                #pragma unroll
                                for (int c = 0; c < 4; c++) {
                                    const float s = hv ? s1[mi][c >> 1] : s0[mi][c >> 1], z = __int_as_float(d[c]);
                                    if (P == 1) v[hv][c] = fmaf(z, s, -PQ_B * s);
                                    else if (p == 0) v[hv][c] = fmaf(z, 256.f * s, -256.f * PQ_B * s);
                                    else v[hv][c] = fmaf(z, s, v[hv][c]);
                                }
                            }
                        #pragma unroll
                        for (int c = 0; c < 4; c++) {
                            float& y = acc[mi][t2 + t][c];
                            y = fmaf(HALVES ? v[0][c] + v[1][c] : v[0][c], xs[c & 1], y);
                        }
                    }
                }
            }
        }
    };
    fetch(kbeg);
    for (int k = kbeg, step = 0; k < kend; k += 64, step++) {
        // the buffer written here was last read in the step before the last barrier
        const int u = step & (NB - 1);
        const bool last = k + 64 >= kend;
        put(u);
        if (NB == 2 && !last) fetch(k + 64);
        __syncthreads();
        if (NB == 1 && !last) fetch(k + 64);
        compute(u);
        if (NB == 1) __syncthreads();
    }
    if (OFFSET) {
        // The minimum terms, sum over the 32-blocks of c[n, b] xsum[m, b], are a product of their
        // own with K / 32 columns: on the f16 tensor cores after the loop, SB superblocks a step
        // (the loads' latency is paid once a step), in the same shared memory. c is taken times 32
        // and xsum over 32 for f16's range; with two planes both are split into two f16 and three
        // of the four products are added.
        constexpr int SB = P == 1 ? 8 : 4, RW = 8 * SB;
        __syncthreads();
        __half* sC = (__half*)sW[0]; __half* sM = (__half*)sX[0][0];     // [plane][row][RW]
        for (int k = kbeg; k < kend; k += 256 * SB) {
            float v[SB / 2][8]; float4 q[SB / 2][2];
            #pragma unroll
            for (int f = 0; f < SB / 2; f++) {
                const int it = tid + 256 * f, sb = it % SB, r = it / SB;  // superblock sb of row r
                const bool in = k + 256 * sb < kend;
                #pragma unroll
                for (int i = 0; i < 8; i++) v[f][i] = 0.f;
                if (in) PqB<F>::minima(w, (long long)min(n0 + r, N - 1) * (K >> 8) + (k >> 8) + sb, v[f]);
                const float4* p = (const float4*)(pq_factors(meta, (long long)(m0 + r) * nb + (k >> 5) + 8 * sb) + 8);
                #pragma unroll
                for (int i = 0; i < 2; i++) q[f][i] = in && r < BM && m0 + r < M ? p[i] : make_float4(0.f, 0.f, 0.f, 0.f);
            }
            #pragma unroll
            for (int f = 0; f < SB / 2; f++) {
                const int it = tid + 256 * f, sb = it % SB, r = it / SB;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const float c = 32.f * v[f][i], x = 0.03125f * ((const float*)&q[f][i >> 2])[i & 3];
                    const __half hc = __float2half_rn(c), hx = __float2half_rn(x);
                    sC[r * RW + 8 * sb + i] = hc;
                    if (P == 2) sC[(128 + r) * RW + 8 * sb + i] = __float2half_rn(c - __half2float(hc));
                    if (r < BM) {
                        sM[r * RW + 8 * sb + i] = hx;
                        if (P == 2) sM[(BM + r) * RW + 8 * sb + i] = __float2half_rn(x - __half2float(hx));
                    }
                }
            }
            __syncthreads();
            if (live)
                #pragma unroll
                for (int e = 0; e < SB / 2; e++) {
                    unsigned a[P][2][4], b[P][TW][2];
                    #pragma unroll
                    for (int p = 0; p < P; p++) {
                        #pragma unroll
                        for (int mi = 0; mi < 2; mi++)
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(a[p][mi][0]), "=r"(a[p][mi][1]), "=r"(a[p][mi][2]), "=r"(a[p][mi][3])
                                : "r"((unsigned)__cvta_generic_to_shared(sC + (p * 128 + wn + mi * 16 + (lane & 15)) * RW + 16 * e + (lane >> 4) * 8)));
                        #pragma unroll
                        for (int t = 0; t < TW; t += 2)
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(b[p][t][0]), "=r"(b[p][t][1]), "=r"(b[p][t + 1][0]), "=r"(b[p][t + 1][1])
                                : "r"((unsigned)__cvta_generic_to_shared(sM + (p * BM + wm + t * 8 + (lane >> 4) * 8 + (lane & 7)) * RW + 16 * e + ((lane >> 3) & 1) * 8)));
                    }
                    #pragma unroll
                    for (int q = 0; q < 2 * P - 1; q++)
                        #pragma unroll
                        for (int i = 0; i < 2 * TW; i++) {
                            float (&d)[4] = acc[i & 1][i >> 1];
                            const unsigned (&f)[4] = a[q == 1 ? P - 1 : 0][i & 1]; const unsigned (&g)[2] = b[q == 2 ? P - 1 : 0][i >> 1];
                            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                                : "r"(f[0]), "r"(f[1]), "r"(f[2]), "r"(f[3]), "r"(g[0]), "r"(g[1]));
                        }
                }
            __syncthreads();
        }
    }
    if (!live) return;
    #pragma unroll
    for (int t = 0; t < TW; t++)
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
                *p = accum ? *p + v : v;
            }
        }
}

// ---- pq_gemmt: the same product in blocks of 128 threads, two to an SM ----------------------
// One waits at its barrier or for its loads while the other multiplies: a tenth faster than one
// block of 256 threads where there are blocks enough. K in steps of 32, double buffered; a warp
// takes 64 rows of W x 64 tokens, 128 sums a thread.
// GLU: W is a gate and an up projection of N / 2 rows each and a block takes 64 rows of both; the
// output is swiglu(gate, up), quantised in P planes as pq_swiglu_quant<P> would.
struct PqOut { signed char *hi, *lo; float2* meta; };
template <int F, int BN, int P, bool GLU>
__device__ __forceinline__ void pq_gemmt(const signed char* q8, const signed char* ql, const float2* meta, const PqW& w, float* y,
    int K, int N, int M, int ldy, int accum, PqOut out) {
    constexpr int BM = 128, NT = BN, XPT = 2 * BM / NT;                  // 16-byte loads of tokens a thread
    constexpr bool HALVES = PqB<F>::HALVES, OFFSET = PqB<F>::OFFSET;
    __shared__ __align__(16) unsigned sW[2][BN][8];
    __shared__ __align__(16) unsigned sX[2][P][BM][8];
    // The minimum terms, sum over the 32-blocks of c[n, b] xsum[m, b], are a product of their own
    // with K / 32 columns: every sixteen blocks, on the f16 tensor cores. c is taken times 32 and
    // xsum over 32 for f16's range; with two planes both are split into two f16 and three of the
    // four products are added.
    __shared__ __align__(16) __half sC[OFFSET ? P : 1][OFFSET ? BN : 1][16];
    __shared__ __align__(16) __half sM[OFFSET ? P : 1][OFFSET ? BM : 1][16];
    __shared__ float sS[2][BN][HALVES ? 2 : 1], sT[2][BM];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, j2 = 2 * (lane & 3);
    const int n0 = blockIdx.y * (GLU ? BN / 2 : BN), m0 = blockIdx.x * BM, nb = K >> 5;
    const int wn = (warp >> 1) * 64, wm = (warp & 1) * 64;
    const long long wrow = (long long)(GLU ? n0 + (tid & 63) + (tid >> 6) * (N / 2) : min(n0 + tid, N - 1)) * nb;
    static_assert(NT == BM, "a thread takes a row of W and a token");
    PqB<F> wf; uint4 xf[P][XPT]; float mf = 0.f; float4 xm[2];
    auto fetch = [&](int b) {
        wf.fetch_block(w, wrow + b);
        if ((b & 7) == 0) {
            wf.fetch_super(w, (wrow + b) >> 3);
            if (OFFSET) {
                const float4* p = (const float4*)(pq_factors(meta, (long long)(m0 + tid) * nb + b) + 8);
                xm[0] = m0 + tid < M ? p[0] : make_float4(0.f, 0.f, 0.f, 0.f);
                xm[1] = m0 + tid < M ? p[1] : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        #pragma unroll
        for (int f = 0; f < XPT; f++) {
            const int it = tid + f * NT, m = m0 + (it >> 1);
            const long long at = (long long)m * K + 32 * b + 16 * (it & 1);
            xf[0][f] = m < M ? *(const uint4*)(q8 + at) : make_uint4(0u, 0u, 0u, 0u);
            if (P == 2) xf[P - 1][f] = m < M ? *(const uint4*)(ql + at) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < BM && m0 + tid < M) mf = *pq_factors(meta, (long long)(m0 + tid) * nb + b);
    };
    auto put = [&](int b) {
        const int u = b & 1;
        unsigned o[8]; float a0, a1, c;
        wf.words(o);
        wf.scale(a0, a1, c);
        uint4* d = (uint4*)sW[u][tid];
        d[0] = make_uint4(o[0], o[1], o[2], o[3]);
        d[1] = make_uint4(o[4], o[5], o[6], o[7]);
        sS[u][tid][0] = a0;
        if (HALVES) sS[u][tid][1] = a1;
        #pragma unroll
        for (int f = 0; f < XPT; f++) {
            const int it = tid + f * NT;
            #pragma unroll
            for (int p = 0; p < P; p++) *(uint4*)(sX[u][p][it >> 1] + 4 * (it & 1)) = xf[p][f];
        }
        if (tid < BM) sT[u][tid] = mf;
        if (OFFSET && (b & 7) == 0) {
            const int half = b & 8; const bool alone = half == 0 && b + 8 >= nb;
            float c[8];
            PqB<F>::minima(wf.h, c);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const float a = 32.f * c[i], x = 0.03125f * ((const float*)&xm[i >> 2])[i & 3];
                const __half ha = __float2half_rn(a), hx = __float2half_rn(x), no = __float2half_rn(0.f);
                sC[0][tid][half + i] = ha; sM[0][tid][half + i] = hx;
                if (P == 2) {
                    sC[OFFSET ? P - 1 : 0][tid][half + i] = __float2half_rn(a - __half2float(ha));
                    sM[OFFSET ? P - 1 : 0][tid][half + i] = __float2half_rn(x - __half2float(hx));
                }
                if (alone)
                    #pragma unroll
                    for (int p = 0; p < P; p++) { sC[OFFSET ? p : 0][tid][8 + i] = no; sM[OFFSET ? p : 0][tid][8 + i] = no; }
            }
        }
    };
    float acc[4][8][4];
    #pragma unroll
    for (int i = 0; i < 128; i++) acc[i >> 5][(i >> 2) & 7][i & 3] = 0.f;
    const bool live = m0 + wm < M && (GLU || n0 + wn < N);
    const int bias[2] = {P == 2 ? 0x4B400000 - (3 << 14) : 0x4B400000, 0x4B400000};
    auto compute = [&](int u) {
        if (!live) return;
        unsigned a[4][4]; float xs[8][2];
        #pragma unroll
        for (int mi = 0; mi < 4; mi++)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3])
                : "r"((unsigned)__cvta_generic_to_shared(sW[u][wn + mi * 16 + (lane & 15)] + (lane >> 4) * 4)));
        #pragma unroll
        for (int i = 0; i < 16; i++) xs[i >> 1][i & 1] = sT[u][wm + (i >> 1) * 8 + j2 + (i & 1)];
        #pragma unroll
        for (int t2 = 0; t2 < 8; t2 += 2) {
            unsigned bs[P][2][2];
            #pragma unroll
            for (int p = 0; p < P; p++)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(bs[p][0][0]), "=r"(bs[p][0][1]), "=r"(bs[p][1][0]), "=r"(bs[p][1][1])
                    : "r"((unsigned)__cvta_generic_to_shared(sX[u][p][wm + t2 * 8 + (lane >> 4) * 8 + (lane & 7)] + ((lane >> 3) & 1) * 4)));
            #pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                float s[2][2];
                #pragma unroll
                for (int r = 0; r < 2; r++) {
                    const float* q = sS[u][wn + mi * 16 + r * 8 + g];
                    s[0][r] = q[0]; if (HALVES) s[1][r] = q[HALVES ? 1 : 0];
                }
                #pragma unroll
                for (int t = 0; t < 2; t++) {
                    float v[2][4];
                    #pragma unroll
                    for (int hv = 0; hv < (HALVES ? 2 : 1); hv++)
                        #pragma unroll
                        for (int p = 0; p < P; p++) {
                            const unsigned a0 = hv ? 0u : a[mi][0], a1 = hv ? 0u : a[mi][1];
                            const unsigned a2 = HALVES && !hv ? 0u : a[mi][2], a3 = HALVES && !hv ? 0u : a[mi][3];
                            int d[4];
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bs[p][t][0]), "r"(bs[p][t][1]), "r"(bias[p]));
                            #pragma unroll
                            for (int c = 0; c < 4; c++) {
                                const float e = s[hv][c >> 1], z = __int_as_float(d[c]);
                                if (P == 1) v[hv][c] = fmaf(z, e, -PQ_B * e);
                                else if (p == 0) v[hv][c] = fmaf(z, 256.f * e, -256.f * PQ_B * e);
                                else v[hv][c] = fmaf(z, e, v[hv][c]);
                            }
                        }
                    #pragma unroll
                    for (int c = 0; c < 4; c++) {
                        float& y = acc[mi][t2 + t][c];
                        y = fmaf(HALVES ? v[0][c] + v[1][c] : v[0][c], xs[t2 + t][c & 1], y);
                    }
                }
            }
        }
    };
    auto minimum = [&]() {
        if (!live) return;
        #pragma unroll
        for (int pq = 0; pq < 2 * P - 1; pq++) {
            const int pa = pq == 1 ? P - 1 : 0, pb = pq == 2 ? P - 1 : 0;
            unsigned a[4][4], b[8][2];
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3])
                    : "r"((unsigned)__cvta_generic_to_shared(&sC[0][0][0] + (pa * BN + wn + mi * 16 + (lane & 15)) * 16 + (lane >> 4) * 8)));
            #pragma unroll
            for (int t = 0; t < 8; t += 2)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b[t][0]), "=r"(b[t][1]), "=r"(b[t + 1][0]), "=r"(b[t + 1][1])
                    : "r"((unsigned)__cvta_generic_to_shared(&sM[0][0][0] + (pb * BM + wm + t * 8 + (lane >> 4) * 8 + (lane & 7)) * 16 + ((lane >> 3) & 1) * 8)));
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                float (&d)[4] = acc[i & 3][i >> 2];
                const unsigned (&f)[4] = a[i & 3]; const unsigned (&h)[2] = b[i >> 2];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                    : "r"(f[0]), "r"(f[1]), "r"(f[2]), "r"(f[3]), "r"(h[0]), "r"(h[1]));
            }
        }
    };
    fetch(0);
    for (int b = 0; b < nb; b++) {
        put(b);
        if (b + 1 < nb) fetch(b + 1);
        __syncthreads();
        compute(b & 1);
        // both halves of the sixteen are there, or this one is the last
        if (OFFSET && ((b & 15) == 8 || ((b & 15) == 0 && b + 8 >= nb))) minimum();
    }
    if constexpr (GLU) {
        // Lane l of a gate's warp and lane l of its up's hold the same rows and tokens: each warp
        // gives the other half of its tokens and finishes the other half, sixteen at a time.
        const bool up = warp >> 1; const int pair = warp & 1;
        float* give = (float*)sW;                                        // [pair][up][lane][16]
        signed char* by = (signed char*)sX;                              // [warp][plane][16 tokens][64]
        static_assert(sizeof(sW) >= 4 * 32 * 16 * 4 && sizeof(sX) >= 4 * P * 16 * 64, "the exchange fits");
        float v[4][4][4];
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            __syncthreads();
            float* to = give + ((pair * 2 + up) * 32 + lane) * 16; const float* from = give + ((pair * 2 + !up) * 32 + lane) * 16;
            #pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                const float (&t)[4] = acc[mi][q], (&u)[4] = acc[mi][4 + q];
                *(float4*)(to + 4 * mi) = make_float4(up ? t[0] : u[0], up ? t[1] : u[1], up ? t[2] : u[2], up ? t[3] : u[3]);
            }
            __syncthreads();
            #pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                const float4 o = *(const float4*)(from + 4 * mi);
                const float ot[4] = {o.x, o.y, o.z, o.w};
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    const float a = up ? ot[c] : acc[mi][q][c], u = up ? acc[mi][4 + q][c] : ot[c];
                    v[q][mi][c] = (a / (1.0f + expf(-a))) * u;
                }
            }
        }
        __syncthreads();
        const int mt = m0 + wm + (up ? 32 : 0);
        signed char* bw = by + warp * P * 16 * 64;
        #pragma unroll
        for (int t2 = 0; t2 < 4; t2 += 2) {
            float2 fac[2][2][2];
            #pragma unroll
            for (int t = 0; t < 2; t++)
                #pragma unroll
                for (int e = 0; e < 2; e++)
                    #pragma unroll
                    for (int bk = 0; bk < 2; bk++) {
                        // token t * 8 + j2 + e, block bk of the 64 rows: four values a lane, lanes g
                        float mx = 0.f;
                        #pragma unroll
                        for (int i = 0; i < 4; i++) mx = fmaxf(mx, fabsf(v[t2 + t][2 * bk + (i >> 1)][2 * (i & 1) + e]));
                        #pragma unroll
                        for (int x = 4; x < 32; x += x) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
                        const float top = P == 1 ? 127.f : 32512.f, inv = mx > 0.f ? top / mx : 0.f, s = mx / top;
                        int sum = 0;
                        #pragma unroll
                        for (int i = 0; i < 4; i++) {
                            const int q = __float2int_rn(v[t2 + t][2 * bk + (i >> 1)][2 * (i & 1) + e] * inv), h = P == 1 ? q : (q + 128) >> 8;
                            sum += q;
                            const int at = (t * 8 + j2 + e) * 64 + 32 * bk + 8 * i + g;
                            bw[at] = (signed char)h;
                            if (P == 2) bw[(P - 1) * 16 * 64 + at] = (signed char)(q - (h << 8));
                        }
                        #pragma unroll
                        for (int x = 4; x < 32; x += x) sum += __shfl_xor_sync(0xffffffffu, sum, x);
                        fac[t][e][bk] = make_float2(s, s * (float)sum);
                    }
            __syncwarp();
            const int m1 = mt + 8 * t2;
            #pragma unroll
            for (int f = 0; f < 2; f++) {
                const int it = lane + 32 * f, m = m1 + (it >> 2);        // sixteen bytes of token m
                const long long to = (long long)m * (N / 2) + n0 + 16 * (it & 3);
                if (m < M) *(uint4*)(out.hi + to) = *(const uint4*)(bw + 16 * it);
                if (P == 2 && m < M) *(uint4*)(out.lo + to) = *(const uint4*)(bw + (P - 1) * 16 * 64 + 16 * it);
            }
            if (g == 0)
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int m = m1 + (i >> 2) * 8 + j2 + ((i >> 1) & 1);
                    const float2 f = fac[i >> 2][(i >> 1) & 1][i & 1];
                    if (m < M) pq_put_factors(out.meta, ((long long)m * (N / 2) + n0) / 32 + (i & 1), f.x, f.y);
                }
            __syncwarp();
        }
        return;
    }
    if (!live) return;
    #pragma unroll
    for (int t = 0; t < 8; t++)
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            const int m = m0 + wm + t * 8 + j2 + (c & 1);
            if (m >= M) continue;
            #pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                const int n = n0 + wn + mi * 16 + (c >> 1) * 8 + g;
                if (n >= N) continue;
                float* p = y + (long long)m * ldy + n;
                *p = accum ? *p + acc[mi][t][c] : acc[mi][t][c];
            }
        }
}

// Launch bounds: one 128-token GEMM block an SM, 255 registers a thread: with 512 threads and 126
// each the K-quant kernels spill and wait.
#define PQ_W const PqW w = {nib, ext, hdr, dd};
#define PQ_ALL(T, F) \
extern "C" __global__ void __launch_bounds__(256) pq_gemv1_##T(const signed char* hi, const signed char* lo, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, float* y, int K, int N, int M, int ldy, int accum) { \
    PQ_W pq_gemv<F, 1>(hi, lo, meta, w, y, K, N, M, ldy, accum); } \
extern "C" __global__ void __launch_bounds__(256) pq_gemv2_##T(const signed char* hi, const signed char* lo, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, float* y, int K, int N, int M, int ldy, int accum) { \
    PQ_W pq_gemv<F, 2>(hi, lo, meta, w, y, K, N, M, ldy, accum); } \
extern "C" __global__ void __launch_bounds__(256) pq_gemv4_##T(const signed char* hi, const signed char* lo, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, float* y, int K, int N, int M, int ldy, int accum) { \
    PQ_W pq_gemv<F, 4>(hi, lo, meta, w, y, K, N, M, ldy, accum); } \
extern "C" __global__ void __launch_bounds__(256) pq_gemv8_##T(const signed char* hi, const signed char* lo, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, float* y, int K, int N, int M, int ldy, int accum) { \
    PQ_W pq_gemv<F, 8>(hi, lo, meta, w, y, K, N, M, ldy, accum); } \
extern "C" __global__ void __launch_bounds__(2048 / PQ_TW, 1) pq_gemm128_##T(const signed char* q8, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, float* y, int K, int N, int M, int ldy, int accum) { \
    PQ_W pq_gemm<F, 128, 1>(q8, q8, meta, w, y, K, N, M, ldy, accum, 0, K); } \
extern "C" __global__ void __launch_bounds__(256, 2) pq_gemm64_##T(const signed char* q8, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, float* y, int K, int N, int M, int ldy, int accum) { \
    PQ_W pq_gemm<F, 64, 1>(q8, q8, meta, w, y, K, N, M, ldy, accum, 0, K); } \
extern "C" __global__ void __launch_bounds__(256, 2) pq_gemm64p_##T(const signed char* q8, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, float* y, int K, int N, int M, int ldy, int accum) { \
    PQ_W const int ns = gridDim.z, z = blockIdx.z; \
    pq_gemm<F, 64, 1>(q8, q8, meta, w, y + (long long)z * M * N, K, N, M, N, 0, pq_part(K, ns, z), pq_part(K, ns, z + 1)); } \
extern "C" __global__ void __launch_bounds__(128, 2) pq_gemm128t_##T(const signed char* q8, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, float* y, int K, int N, int M, int ldy, int accum) { \
    PQ_W pq_gemmt<F, 128, 1, false>(q8, q8, meta, w, y, K, N, M, ldy, accum, PqOut{}); } \
extern "C" __global__ void __launch_bounds__(128, 2) pq_gemm128tw_##T(const signed char* q8, const signed char* ql, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, float* y, int K, int N, int M, int ldy, int accum) { \
    PQ_W pq_gemmt<F, 128, 2, false>(q8, ql, meta, w, y, K, N, M, ldy, accum, PqOut{}); } \
extern "C" __global__ void __launch_bounds__(128, 2) pq_gemm_glu1_##T(const signed char* q8, const signed char* ql, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, signed char* ohi, signed char* olo, float2* ometa, int K, int N, int M) { \
    PQ_W pq_gemmt<F, 128, 1, true>(q8, ql, meta, w, nullptr, K, N, M, 0, 0, PqOut{ohi, olo, ometa}); } \
extern "C" __global__ void __launch_bounds__(128, 2) pq_gemm_glu2_##T(const signed char* q8, const signed char* ql, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, signed char* ohi, signed char* olo, float2* ometa, int K, int N, int M) { \
    PQ_W pq_gemmt<F, 128, 2, true>(q8, ql, meta, w, nullptr, K, N, M, 0, 0, PqOut{ohi, olo, ometa}); } \
extern "C" __global__ void __launch_bounds__(2048 / PQ_TW, 1) pq_gemm128w_##T(const signed char* q8, const signed char* ql, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, float* y, int K, int N, int M, int ldy, int accum) { \
    PQ_W pq_gemm<F, 128, 2>(q8, ql, meta, w, y, K, N, M, ldy, accum, 0, K); } \
extern "C" __global__ void __launch_bounds__(256, 2) pq_gemm64w_##T(const signed char* q8, const signed char* ql, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, float* y, int K, int N, int M, int ldy, int accum) { \
    PQ_W pq_gemm<F, 64, 2>(q8, ql, meta, w, y, K, N, M, ldy, accum, 0, K); } \
extern "C" __global__ void __launch_bounds__(256, 2) pq_gemm64pw_##T(const signed char* q8, const signed char* ql, const float2* meta, const unsigned char* nib, const unsigned char* ext, \
    const unsigned char* hdr, const unsigned char* dd, float* y, int K, int N, int M, int ldy, int accum) { \
    PQ_W const int ns = gridDim.z, z = blockIdx.z; \
    pq_gemm<F, 64, 2>(q8, ql, meta, w, y + (long long)z * M * N, K, N, M, N, 0, pq_part(K, ns, z), pq_part(K, ns, z + 1)); }
PQ_ALL(q4k, PQ_4K)
PQ_ALL(q5k, PQ_5K)
PQ_ALL(q6k, PQ_6K)
PQ_ALL(iq4xs, PQ_XS)
PQ_ALL(iq4nl, PQ_NL)
PQ_ALL(q80, PQ_80)
"#;

macro_rules! names {
    ($($t:literal),*) => { &["pq_quant1", "pq_quant2", "pq_quant2_ring", "pq_sum_parts",
        "pq_rmsnorm_quant2", "pq_swiglu_quant2", "pq_gate_quant2", "pq_gated_rmsnorm_quant2",
        "pq_rmsnorm_quant1", "pq_swiglu_quant1", "pq_gate_quant1", "pq_gated_rmsnorm_quant1",
        $(concat!("pq_gemv1_", $t), concat!("pq_gemv2_", $t), concat!("pq_gemv4_", $t), concat!("pq_gemv8_", $t),
          concat!("pq_gemm128_", $t), concat!("pq_gemm64_", $t), concat!("pq_gemm64p_", $t), concat!("pq_gemm64pw_", $t),
          concat!("pq_gemm128t_", $t), concat!("pq_gemm_glu1_", $t), concat!("pq_gemm_glu2_", $t), concat!("pq_gemm128tw_", $t),
          concat!("pq_gemm128w_", $t), concat!("pq_gemm64w_", $t)),*] };
}
pub const NAMES: &[&str] = names!("q4k", "q5k", "q6k", "iq4xs", "iq4nl", "q80");
