//! Quantised-weight prefill GEMMs: the CUDA twins of Metal's `gemm_mm_*` family
//! (`ojas-metal/src/kernels/gemv.rs`), same entry names, same weight layouts, same contract:
//! f32 activations `x[M, K]` (row-major), quantised weights `W[N, K]` (one output per row, so
//! `y = x · Wᵀ`), f32 accumulation, f32 `y[M, N]`, `accum != 0` adds into `y`.
//!
//! One tensor-core pipeline serves all six: `gemm_mm_f16`'s m16n8k16 f16 mma with
//! ldmatrix fragments, except that the W tile is dequantised to f16 in shared memory by a
//! per-format loader instead of being copied. Each thread owns one 32-block of the 64-wide
//! k step; the raw bytes of step s+1 are read into registers while step s's MMAs run
//! (`gq_core` below). Like Metal, activations are rounded to f16 on their way into the
//! tile; the tensor core sums each 32 products in f16 and the partial sums are
//! accumulated in f32.
//!
//! | entry              | weights (row n)                                                     |
//! |--------------------|---------------------------------------------------------------------|
//! | `gemm_mm_q4`       | Q4 "pair" (`ojas_formats::quant::q4_pair_*`): `w4[N][K/2]`, byte j of a 32-block = elems 2j (low nibble), 2j+1 (high); f16 `scale[N][K/32]`; `v = (q - 8)·s` |
//! | `gemm_mm_q4l`      | Q4L (Q4_K relaid by `relayout_q4k_q4l`): same nibble packing, f16 `qa[N][K/32]`, `qb[N][K/32]`; `v = qa·q + qb` |
//! | `gemm_mm_q4l_hb`   | Q4L with f16 activations `x` (`copy_f32_half` first)                |
//! | `gemm_mm_q6k`      | GGML Q6_K super-blocks, 210 B / 256 weights, row-major              |
//! | `gemm_mm_q8`       | per-row symmetric int8 `w8[N][K]`, f32 `scale[N]`. The int8 values are exact in f16, so the scale is applied in f32 to the accumulator (Metal rounds it to half first) |
//! | `gemm_mm_q8_0`     | GGML Q8_0 blocks, 34 B / 32 weights (half scale, 32 int8), row-major: a GGUF's own Q8_0 tensors, read in place |
//! | `gemm_mm_q4k`      | GGML Q4_K super-blocks, 144 B / 256 weights, read in place          |
//! | `gemm_mm_q5_0`     | GGML Q5_0 blocks, 22 B / 32 weights, read in place                  |
//! | `gemm_mm_f16w`     | f16 rows `w[N][K]`                                                  |
//! | `gemm_moe_<fmt>`   | one of the formats above per expert, `ebytes` apart; rows grouped by expert (`offs`) |
//!
//! Launch geometry: a 64-token x 128-output tile per block of 256 threads. Pointers come
//! first, then the u32 constants in Metal's buffer order:
//!
//! | entry              | args                                               | grid                                     |
//! |--------------------|----------------------------------------------------|------------------------------------------|
//! | `gemm_mm_q4`       | x, w4, y, scale, K, N, accum, M                    | `[ceil(N/128), ceil(M/64), 1]`           |
//! | `gemm_mm_q4l`      | x, w4, y, qa, qb, K, N, accum, M                   | `[ceil(N/128), ceil(M/64), 1]`           |
//! | `gemm_mm_q4l_hb`   | xh(f16), w4, y, qa, qb, K, N, accum, M             | `[ceil(N/128), ceil(M/64), 1]`           |
//! | `gemm_mm_q6k`      | x, w6, y, K, N, accum, M                           | `[ceil(N/128), ceil(M/64), 1]`           |
//! | `gemm_mm_q8`       | x, w8, y, scale(f32), K, N, accum, M               | `[ceil(N/128), ceil(M/64), 1]`           |
//! | `gemm_mm_q8_0`     | x, w(blocks), y, K, N, accum, M                    | `[ceil(N/128), ceil(M/64), 1]`           |
//! | `gemm_mm_q4l_sk`   | xh(f16), w4, y, qa, qb, K, N, M, nsplit            | `[ceil(N/128), ceil(M/64), nsplit]`      |
//! | `gemm_mm_q8_0_sk`  | xh(f16), w, y, K, N, M, nsplit                     | `[ceil(N/128), ceil(M/64), nsplit]`      |
//! | `gemm_mm_q6k_sk`   | xh(f16), w6, y, K, N, M, nsplit                    | `[ceil(N/128), ceil(M/64), nsplit]`      |
//! | `gemm_mm_f16_sk`   | x, w(f16), y, K, N, M, nsplit                      | `[ceil(N/128), ceil(M/64), nsplit]`      |
//! | `gemm_mm_{q4l,q8_0}{,_sk}_h` | as the entry without `_h`                | same                                     |
//! | `gemm_mm_{q4k,q5_0,f16w}` | x, w, y, K, N, accum, M                      | `[ceil(N/128), ceil(M/64), 1]`           |
//! | `gemm_moe_<fmt>{,_h}` | x, w, y, offs, K, N, ebytes                     | `[ceil(N/128), ceil(max rows/64), experts]` |
//!
//! The `_h` entries sum each 32 products in f16 on the tensor core (full rate on GeForce
//! parts) before accumulating in f32: 10-20 % faster, 1e-3 of relative error on a hidden
//! state against 1e-4 for the f32-accumulating entries. The decision models' one-pass
//! (`fast`) mode uses them; the exact and split modes use the plain entries.
//!
//! The `_sk` forms exist for short chunks: at M ≤ 128 a plain launch is one or two rows of
//! N/128 blocks, each walking all of K alone, which leaves most of the GPU idle; split-K
//! puts `nsplit` blocks on every tile, each adding its slice of K into `y` with f32 atomics
//! (so `y` holds what is to be accumulated into: zero it first for a plain product). The
//! quantized `_sk` forms take the activations as f16 (`copy_f32_half` once per matmul): the
//! tile would round them to f16 anyway, and converting once spares every block that reads
//! the same rows its own conversion.
//!
//! Shapes: any M and N (bounds masked on load and store; unlike Metal nothing is written
//! past row M, so y needs no padding). K % 32 == 0, K % 256 for Q6_K, as the block formats
//! require. `_sk`'s partition is Metal's: `kper = ((K / nsplit) / 32) · 32`, the last one
//! takes the remainder.
pub const BODY: &str = r#"

// With OJAS_WATCHDOG defined (env OJAS_CUDA_WATCHDOG at compile time), a loop that has run for
// about a second of SM clocks aborts its launch, so a kernel that would hang reports an error
// instead of tripping the display driver's timeout.
#ifndef OJAS_WD_DEFINED
#define OJAS_WD_DEFINED
#ifdef OJAS_WATCHDOG
#define OJAS_WD_START const long long ojas_wd0 = clock64();
#define OJAS_WD_TICK if (clock64() - ojas_wd0 > 1500000000LL) __trap();
#else
#define OJAS_WD_START
#define OJAS_WD_TICK
#endif
#endif
#define GQ_BN 128
#define GQ_BK 64
#define GQ_SROW 72
#define GQ_GROUP 8

// 8 nibbles of `u` (byte j: low then high) -> 4 half2 of a*q + c, one rounding each.
__device__ __forceinline__ void gq_nib8(unsigned u, float a, float c, unsigned* o) {
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned by = (u >> (8 * j)) & 0xffu;
        __half2 h = __floats2half2_rn(fmaf(a, (float)(by & 15u), c), fmaf(a, (float)(by >> 4), c));
        o[j] = *(unsigned*)&h;
    }
}

// 32 halves (16 packed pairs) to d, 16-byte aligned.
__device__ __forceinline__ void gq_put32(__half* d, const unsigned* o) {
    #pragma unroll
    for (int i = 0; i < 4; i++)
        *(uint4*)(d + 8 * i) = make_uint4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
}

// ---- weight formats. fetch(n, k): raw bytes of weights k..k+31 of row n into registers
// (k is 32-aligned: one 32-block, or a 32-run of a Q6_K super-block); put(d): dequantise
// those 32 to f16 at d (16-byte aligned); cs(n): per-output scale applied to the f32
// accumulator (1 unless the format has one).

// Q4 pair layout, symmetric: v = (q - 8) * s
struct GqQ4 {
    const unsigned char* w; const __half* s; int K;
    uint4 b; float sc;
    __device__ __forceinline__ void fetch(int n, int k) {
        b = *(const uint4*)(w + (long long)n * (K >> 1) + (k >> 1));
        sc = __half2float(s[(long long)n * (K >> 5) + (k >> 5)]);
    }
    __device__ __forceinline__ void put(__half* d) const {
        unsigned o[16];
        gq_nib8(b.x, sc, -8.f * sc, o);
        gq_nib8(b.y, sc, -8.f * sc, o + 4);
        gq_nib8(b.z, sc, -8.f * sc, o + 8);
        gq_nib8(b.w, sc, -8.f * sc, o + 12);
        gq_put32(d, o);
    }
    __device__ __forceinline__ float cs(int) const { return 1.f; }
};

// A nibble q as the half 1024 + q is its bits or-ed into 0x6400; two of them land in one
// register by masking the byte's halves into place. Subtracting 1024 (exact) leaves q as
// a half, and one fused multiply-add per pair gives qa*q + qb rounded once — what the f32
// path rounds to as well, at a third of the instructions.
__device__ __forceinline__ unsigned gq_nib2h(unsigned byte) {
    return 0x64006400u | (byte & 0x0fu) | ((byte & 0xf0u) << 12);
}

__device__ __forceinline__ void gq_nib8h(unsigned u, __half2 a2, __half2 c2, unsigned* o) {
    const __half2 k1024 = __floats2half2_rn(1024.f, 1024.f);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned h = gq_nib2h((u >> (8 * j)) & 0xffu);
        __half2 q = __hsub2(*(const __half2*)&h, k1024);
        __half2 v = __hfma2(q, a2, c2);
        o[j] = *(unsigned*)&v;
    }
}

// Q4L: same nibble packing, v = qa * q + qb
struct GqQ4L {
    const unsigned char* w; const __half* qa; const __half* qb; int K;
    uint4 b; __half2 a2, c2;
    __device__ __forceinline__ void fetch(int n, int k) {
        b = *(const uint4*)(w + (long long)n * (K >> 1) + (k >> 1));
        long long bi = (long long)n * (K >> 5) + (k >> 5);
        a2 = __half2half2(qa[bi]);
        c2 = __half2half2(qb[bi]);
    }
    __device__ __forceinline__ void put(__half* d) const {
        unsigned o[16];
        gq_nib8h(b.x, a2, c2, o);
        gq_nib8h(b.y, a2, c2, o + 4);
        gq_nib8h(b.z, a2, c2, o + 8);
        gq_nib8h(b.w, a2, c2, o + 12);
        gq_put32(d, o);
    }
    __device__ __forceinline__ float cs(int) const { return 1.f; }
};

// 4 int8 in `u` -> 2 half2 (exact)
__device__ __forceinline__ void gq_i8x4(unsigned u, unsigned* o) {
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        float lo = (float)(signed char)((u >> (16 * j)) & 0xffu);
        float hi = (float)(signed char)((u >> (16 * j + 8)) & 0xffu);
        __half2 h = __floats2half2_rn(lo, hi);
        o[j] = *(unsigned*)&h;
    }
}

// Q8: per-row int8, exact in f16; the row scale goes on the accumulator
struct GqQ8 {
    const signed char* w; const float* s; int K;
    uint4 b0, b1;
    __device__ __forceinline__ void fetch(int n, int k) {
        const uint4* p = (const uint4*)(w + (long long)n * K + k);
        b0 = p[0]; b1 = p[1];
    }
    __device__ __forceinline__ void put(__half* d) const {
        unsigned o[16];
        gq_i8x4(b0.x, o); gq_i8x4(b0.y, o + 2); gq_i8x4(b0.z, o + 4); gq_i8x4(b0.w, o + 6);
        gq_i8x4(b1.x, o + 8); gq_i8x4(b1.y, o + 10); gq_i8x4(b1.z, o + 12); gq_i8x4(b1.w, o + 14);
        gq_put32(d, o);
    }
    __device__ __forceinline__ float cs(int n) const { return s[n]; }
};

// GGML Q8_0: { half d; i8 qs[32]; } per 32, 34 B: v = d * q. The 32 qs start 2 bytes into
// a 2-byte-aligned block, so they are read as the nine 4-byte words that cover them and
// funnel-shifted into place (no divergence: the shift is 0 or 16 per thread). An int8 q
// flipped to q + 128 is the half 1152 + q when or-ed into 0x6400; one subtraction and one
// multiply per pair.
struct GqQ80 {
    const unsigned char* w; int K;
    unsigned wv[9]; int sh; __half2 d2;
    __device__ __forceinline__ void fetch(int n, int k) {
        const unsigned char* b = w + ((long long)n * (K >> 5) + (k >> 5)) * 34;
        d2 = __half2half2(*(const __half*)b);
        // a 64-bit integer on every host: `unsigned long` is 32 bits on Windows (LLP64)
        const unsigned long long a = (unsigned long long)(b + 2);
        const unsigned* p = (const unsigned*)(a & ~3ull);
        sh = (a & 2) ? 16 : 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) wv[i] = p[i];
        wv[8] = sh ? p[8] : 0u;
    }
    __device__ __forceinline__ void put(__half* d) const {
        const __half2 k1152 = __floats2half2_rn(1152.f, 1152.f);
        unsigned o[16];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const unsigned q = __funnelshift_r(wv[i], wv[i + 1], sh);
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                unsigned bytes = ((q >> (16 * j)) & 0xffffu) ^ 0x8080u;
                unsigned h = 0x64006400u | (bytes & 0xffu) | ((bytes & 0xff00u) << 8);
                __half2 v = __hmul2(__hsub2(*(const __half2*)&h, k1152), d2);
                o[2 * i + j] = *(unsigned*)&v;
            }
        }
        gq_put32(d, o);
    }
    __device__ __forceinline__ float cs(int) const { return 1.f; }
};

// Plain f16 rows, copied through the same pipeline so split-K serves f16 weights too.
struct GqF16 {
    const __half* w; int K;
    uint4 b[4];
    __device__ __forceinline__ void fetch(int n, int k) {
        const uint4* p = (const uint4*)(w + (long long)n * K + k);
        #pragma unroll
        for (int i = 0; i < 4; i++) b[i] = p[i];
    }
    __device__ __forceinline__ void put(__half* d) const {
        #pragma unroll
        for (int i = 0; i < 4; i++) *(uint4*)(d + 8 * i) = b[i];
    }
    __device__ __forceinline__ float cs(int) const { return 1.f; }
};

// GGML Q6_K: { u8 ql[128]; u8 qh[64]; i8 scales[16]; half d; } per 256. A 32-aligned run of
// 32 spans two scales; its ql / qh are 32 consecutive bytes each (2-byte aligned: blocks
// are 210 B, read as u16).
struct GqQ6K {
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
        gq_put32(d, o);
    }
    __device__ __forceinline__ float cs(int) const { return 1.f; }
};


// IQ4 codebook shared by IQ4_NL and IQ4_XS: a 4-bit index into 16 fixed levels.
__constant__ signed char GQ_KV_C[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// the codebook in shared memory (four words in four banks: any mix of lanes reading it is
// conflict-free), filled by each IQ4 entry before its first use; constant memory serialises
// lanes that read different entries
__shared__ signed char GQ_KV[16];
__device__ __forceinline__ void gq_kv_init() {
    if (threadIdx.x < 16) GQ_KV[threadIdx.x] = GQ_KV_C[threadIdx.x];
    __syncthreads();
}

__device__ __forceinline__ void gq_pack_f(const float* v, unsigned* o) {
    #pragma unroll
    for (int i = 0; i < 16; i++) { __half2 h = __floats2half2_rn(v[2 * i], v[2 * i + 1]); o[i] = *(unsigned*)&h; }
}

// GGML Q5_K: { half d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]; } per 256, 176 B (16-byte
// aligned blocks). A 32-run is sub-block `sub`: its nibbles are qs[32*(sub/2) ..] (low nibble
// for even `sub`, high for odd), its 5th bit is bit `sub` of qh[0..32]; v = d*sc*q - dmin*m.
struct GqQ5K {
    const unsigned char* w; int K;
    uint4 q0, q1, h0, h1; float d1, m1; int hi, sub;
    __device__ __forceinline__ void fetch(int n, int k) {
        const unsigned char* b = w + ((long)n * (K >> 8) + (k >> 8)) * 176;
        sub = (k & 255) >> 5; hi = sub & 1;
        const int j = sub >> 1;
        float d = __half2float(*(const __half*)b), dmin = __half2float(*(const __half*)(b + 2));
        const unsigned char* sc = b + 4;
        int s, m;
        if (sub < 4) { s = sc[sub] & 63; m = sc[sub + 4] & 63; }
        else { s = (sc[sub + 4] & 15) | ((sc[sub - 4] >> 6) << 4); m = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
        d1 = d * (float)s; m1 = dmin * (float)m;
        q0 = *(const uint4*)(b + 48 + 32 * j); q1 = *(const uint4*)(b + 64 + 32 * j);
        h0 = *(const uint4*)(b + 16); h1 = *(const uint4*)(b + 32);
    }
    __device__ __forceinline__ void put(__half* d) const {
        unsigned qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        unsigned qh[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        float v[32];
        #pragma unroll
        for (int i = 0; i < 8; i++)
            #pragma unroll
            for (int jb = 0; jb < 4; jb++) {
                unsigned q = (((qs[i] >> (8 * jb)) >> (4 * hi)) & 15u) + 16u * (((qh[i] >> (8 * jb)) >> sub) & 1u);
                v[4 * i + jb] = fmaf(d1, (float)q, -m1);
            }
        unsigned o[16];
        gq_pack_f(v, o);
        gq_put32(d, o);
    }
    __device__ __forceinline__ float cs(int) const { return 1.f; }
};

// GGML IQ4_XS: { half d; u16 scales_h; u8 scales_l[4]; u8 qs[128]; } per 256, 136 B. A 32-run is
// sub-block ib: 16 bytes whose low nibbles are values 0..15 and high nibbles 16..31, each an
// index into the codebook; v = d * (scale6 - 32) * kv[idx].
struct GqIQ4XS {
    const unsigned char* w; int K;
    unsigned qw[4]; float dl;
    __device__ __forceinline__ void fetch(int n, int k) {
        const unsigned char* b = w + ((long)n * (K >> 8) + (k >> 8)) * 136;
        const int ib = (k & 255) >> 5;
        float d = __half2float(*(const __half*)b);
        unsigned sh = (unsigned)b[2] | ((unsigned)b[3] << 8);
        unsigned ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((sh >> (2 * ib)) & 3u) << 4);
        dl = d * (float)((int)ls - 32);
        const unsigned* p = (const unsigned*)(b + 8 + 16 * ib);
        #pragma unroll
        for (int i = 0; i < 4; i++) qw[i] = p[i];
    }
    __device__ __forceinline__ void put(__half* d) const {
        float v[32];
        #pragma unroll
        for (int e = 0; e < 16; e++) {
            unsigned by = (qw[e >> 2] >> (8 * (e & 3))) & 0xffu;
            v[e] = dl * (float)GQ_KV[by & 15u];
            v[16 + e] = dl * (float)GQ_KV[by >> 4];
        }
        unsigned o[16];
        gq_pack_f(v, o);
        gq_put32(d, o);
    }
    __device__ __forceinline__ float cs(int) const { return 1.f; }
};

// GGML Q4_K: { half d; half dmin; u8 scales[12]; u8 qs[128]; } per 256, 144 B. A 32-aligned run
// of 32 is one sub-block: one 6-bit scale and min, and one nibble of each of 32 consecutive
// bytes (low nibbles for even sub-blocks, high for odd). v = (d * sc) * q - dmin * m.
struct GqQ4K {
    const unsigned char* w; int K;
    uint4 b0, b1; float a, c; int sh;
    __device__ __forceinline__ void fetch(int n, int k) {
        const unsigned char* b = w + ((long long)n * (K >> 8) + (k >> 8)) * 144;
        const int sub = (k & 255) >> 5;
        const unsigned char* sc = b + 4;
        unsigned s, m;
        if (sub < 4) { s = sc[sub] & 63u; m = sc[sub + 4] & 63u; }
        else { s = (sc[sub + 4] & 0xFu) | ((sc[sub - 4] >> 6) << 4); m = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
        a = __half2float(*(const __half*)b) * (float)s;
        c = -__half2float(*(const __half*)(b + 2)) * (float)m;
        const uint4* q = (const uint4*)(b + 16 + 32 * (sub >> 1));
        b0 = q[0]; b1 = q[1];
        sh = (sub & 1) * 4;
    }
    __device__ __forceinline__ void put(__half* d) const {
        const unsigned u[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        unsigned o[16];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                const unsigned q0 = (u[i] >> (16 * j + sh)) & 15u, q1 = (u[i] >> (16 * j + 8 + sh)) & 15u;
                __half2 h = __floats2half2_rn(fmaf(a, (float)q0, c), fmaf(a, (float)q1, c));
                o[2 * i + j] = *(unsigned*)&h;
            }
        }
        gq_put32(d, o);
    }
    __device__ __forceinline__ float cs(int) const { return 1.f; }
};

// GGML IQ4_NL: { half d; u8 qs[16]; } per 32, 18 B: nibble layout as IQ4_XS, v = d * kv[idx].
struct GqIQ4NL {
    const unsigned char* w; int K;
    unsigned qw[4]; float dl;
    __device__ __forceinline__ void fetch(int n, int k) {
        const unsigned char* b = w + ((long)n * (K >> 5) + (k >> 5)) * 18;
        dl = __half2float(*(const __half*)b);
        const unsigned short* p = (const unsigned short*)(b + 2);
        #pragma unroll
        for (int i = 0; i < 4; i++) qw[i] = (unsigned)p[2 * i] | ((unsigned)p[2 * i + 1] << 16);
    }
    __device__ __forceinline__ void put(__half* d) const {
        float v[32];
        #pragma unroll
        for (int e = 0; e < 16; e++) {
            unsigned by = (qw[e >> 2] >> (8 * (e & 3))) & 0xffu;
            v[e] = dl * (float)GQ_KV[by & 15u];
            v[16 + e] = dl * (float)GQ_KV[by >> 4];
        }
        unsigned o[16];
        gq_pack_f(v, o);
        gq_put32(d, o);
    }
    __device__ __forceinline__ float cs(int) const { return 1.f; }
};

// GGML Q5_0: { half d; u8 qh[4]; u8 qs[16]; } per 32, 22 B (2-byte aligned, read as u16).
// Element j < 16 is the low nibble of qs[j], j >= 16 the high nibble of qs[j - 16]; bit j of
// qh is its fifth bit. v = d * (q - 16).
struct GqQ50 {
    const unsigned char* w; int K;
    unsigned qs[4], qh; float d;
    __device__ __forceinline__ void fetch(int n, int k) {
        const unsigned short* b = (const unsigned short*)(w + ((long long)n * (K >> 5) + (k >> 5)) * 22);
        d = __half2float(*(const __half*)b);
        qh = (unsigned)b[1] | ((unsigned)b[2] << 16);
        #pragma unroll
        for (int i = 0; i < 4; i++) qs[i] = (unsigned)b[3 + 2 * i] | ((unsigned)b[4 + 2 * i] << 16);
    }
    __device__ __forceinline__ void put(__half* dst) const {
        unsigned o[16];
        #pragma unroll
        for (int p = 0; p < 16; p++) {
            float v[2];
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                const int j = 2 * p + e, byte = j & 15;
                const unsigned bv = (qs[byte >> 2] >> (8 * (byte & 3))) & 0xFFu;
                const unsigned q = (j < 16 ? (bv & 15u) : (bv >> 4)) | (((qh >> j) & 1u) << 4);
                v[e] = d * (float)((int)q - 16);
            }
            __half2 h = __floats2half2_rn(v[0], v[1]);
            o[p] = *(unsigned*)&h;
        }
        gq_put32(dst, o);
    }
    __device__ __forceinline__ float cs(int) const { return 1.f; }
};

// ---------------------------------------------------------------------------------------
// gq_core: y[M,N] (+)= x[M, kbeg..kend) · W[N, kbeg..kend)^T.
//
// Block tile BM tokens x 128 outputs, k step 64, NW warps in a (BM/32) x (NW/(BM/32)) grid,
// each warp 32 tokens x (128/WN) outputs. BM = 128 is gemm_mm_f16's tile; 64 and 32 pad
// short chunks less. In the W tile thread t owns row t/2, 32-block t%2 of the step: one
// 16-byte read of nibbles (or 32 B of int8) and one scale per thread per step, a warp's
// reads filling whole 32-byte sectors. One shared-memory stage with the next step's raw
// bytes staged in registers: at every step the registers are dequantised into the tile,
// the next step's reads are issued, and the MMAs run while they land.
// HACC: the tensor core sums each 32 products in f16 (full rate on GeForce parts, where
// f32 accumulation runs at half rate) and the partial sums are added to f32 accumulators;
// the `_h` entries, 10-20 % faster on Kev's shapes, for the decision models' one-pass
// mode. Without it every product lands in f32: the exact and split modes' entries.
// Grouped raster over (N tiles, M tiles) as in gemm_mm_f16, so a wave shares x and W in L2.
// A split's range may end on a half step: the second 32-block of that step is zero.
// Rows past M are padding: a warp whose 32 rows are all padding issues no MMAs, and one
// whose second 16 rows are skips theirs, so a ragged M costs its tokens, not its tile.
// ---------------------------------------------------------------------------------------
template <class WF, int BM, bool XH, bool ATOMIC, bool HACC, int NW>
__device__ __forceinline__ void gq_core(const void* xv, const WF& wf0, float* y, int K, int N, int M,
                                        int accum, int kbeg, int kend) {
    constexpr int NT = 32 * NW;                            // threads
    constexpr int WM = BM / 32, WN = NW / WM, WNW = GQ_BN / WN, NI = WNW / 8;
    constexpr int FPT = (GQ_BN * 2) / NT;                  // 32-blocks of W per thread per step
    constexpr int XCH = XH ? BM * 8 : BM * 16;             // 16-byte x chunks in the tile
    constexpr int XI = (XCH + NT - 1) / NT;                // per thread (idle past XCH)
    __shared__ __align__(16) __half sA[BM * GQ_SROW];
    __shared__ __align__(16) __half sB[GQ_BN * GQ_SROW];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, R = lane >> 2, Q = lane & 3;
    const int nN = gridDim.x, nM = gridDim.y;
    const int lin = blockIdx.y * nN + blockIdx.x;
    const int per_group = GQ_GROUP * nN;
    const int first_m = (lin / per_group) * GQ_GROUP;
    const int gsz = min(nM - first_m, GQ_GROUP);
    const int in_g = lin % per_group;
    const int m0 = (first_m + in_g % gsz) * BM;
    const int n0 = (in_g / gsz) * GQ_BN;
    // a grid sized for the largest M serves smaller ones (the expert GEMMs): no tokens, no work
    if (m0 >= M) return;
    // warps wm = 0 are warps 0..WN-1: one per SM sub-partition, so when the rows of
    // wm = 1 are all padding and those warps skip the MMAs, every sub-partition is relieved
    const int wm = warp / WN, wn = warp % WN;
    // 16-row halves of this warp's 32 rows that hold tokens (the rest is padding past M)
    const bool live0 = m0 + wm * 32 < M, live1 = m0 + wm * 32 + 16 < M;
    const int nk = (kend - kbeg + GQ_BK - 1) / GQ_BK;
    // W rows and 32-blocks this thread fills (item = row * 2 + block); rows past N read
    // row N-1 (never stored)
    WF wf[FPT];
    int wrow[FPT], wk[FPT];
    __half* wdst[FPT];
    bool have[FPT];
    #pragma unroll
    for (int f = 0; f < FPT; f++) {
        const int item = tid + f * NT;
        wf[f] = wf0;
        wrow[f] = min(n0 + (item >> 1), N - 1);
        wk[f] = (item & 1) * 32;
        wdst[f] = &sB[(item >> 1) * GQ_SROW + wk[f]];
        have[f] = false;
    }

    float acc[2][NI][4];
    #pragma unroll
    for (int a = 0; a < 2; a++)
        #pragma unroll
        for (int b = 0; b < NI; b++)
            #pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;

    float4 xa[XI];
    uint4 xq[XI];
    auto load_x = [&](int k0) {
        #pragma unroll
        for (int i = 0; i < XI; i++) {
            int idx = tid + i * NT;
            if (idx >= XCH) break;
            if (XH) {
                int r = idx >> 3, c = (idx & 7) * 8, m = m0 + r;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (m < M && k0 + c < kend) v = *(const uint4*)((const __half*)xv + (long long)m * K + k0 + c);
                xq[i] = v;
            } else {
                int r = idx >> 4, c = (idx & 15) * 4, m = m0 + r;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (m < M && k0 + c < kend) v = *(const float4*)((const float*)xv + (long long)m * K + k0 + c);
                xa[i] = v;
            }
        }
    };
    auto store_x = [&]() {
        #pragma unroll
        for (int i = 0; i < XI; i++) {
            int idx = tid + i * NT;
            if (idx >= XCH) break;
            if (XH) {
                int r = idx >> 3, c = (idx & 7) * 8;
                *(uint4*)(&sA[r * GQ_SROW + c]) = xq[i];
            } else {
                int r = idx >> 4, c = (idx & 15) * 4;
                __half2 lo = __floats2half2_rn(xa[i].x, xa[i].y);
                __half2 hi = __floats2half2_rn(xa[i].z, xa[i].w);
                uint2 u;
                u.x = *(unsigned*)&lo;
                u.y = *(unsigned*)&hi;
                *(uint2*)(&sA[r * GQ_SROW + c]) = u;
            }
        }
    };
    auto fetch_w = [&](int k0) {
        #pragma unroll
        for (int f = 0; f < FPT; f++) {
            have[f] = k0 + wk[f] < kend;
            if (have[f]) wf[f].fetch(wrow[f], k0 + wk[f]);
        }
    };
    auto put_w = [&]() {
        #pragma unroll
        for (int f = 0; f < FPT; f++) {
            if (have[f]) {
                wf[f].put(wdst[f]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) *(uint4*)(wdst[f] + 8 * i) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto compute = [&]() {
        if (!live0) return;
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            unsigned hacc[2][NI][2];                   // f16 partial sums (HACC only)
            #pragma unroll
            for (int a = 0; a < 2; a++)
                #pragma unroll
                for (int b = 0; b < NI; b++) { hacc[a][b][0] = 0u; hacc[a][b][1] = 0u; }
            #pragma unroll
            for (int ks = half * 32; ks < half * 32 + 32; ks += 16) {
                unsigned a[2][4], b[NI][2];
                #pragma unroll
                for (int mi = 0; mi < 2; mi++) {
                    if (mi == 1 && !live1) break;
                    const __half* ap = sA + (wm * 32 + mi * 16 + (lane & 15)) * GQ_SROW + ks + (lane >> 4) * 8;
                    unsigned sa = (unsigned)__cvta_generic_to_shared(ap);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"(sa));
                }
                #pragma unroll
                for (int ni = 0; ni < NI; ni += 2) {
                    const __half* bp = sB + (wn * WNW + ni * 8 + (lane >> 4) * 8 + (lane & 7)) * GQ_SROW
                        + ks + ((lane >> 3) & 1) * 8;
                    unsigned sb = (unsigned)__cvta_generic_to_shared(bp);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b[ni][0]), "=r"(b[ni][1]), "=r"(b[ni + 1][0]), "=r"(b[ni + 1][1]) : "r"(sb));
                }
                #pragma unroll
                for (int mi = 0; mi < 2; mi++) {
                    if (mi == 1 && !live1) break;
                    #pragma unroll
                    for (int ni = 0; ni < NI; ni++) {
                        if constexpr (HACC) {
                            asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                                : "+r"(hacc[mi][ni][0]), "+r"(hacc[mi][ni][1])
                                : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[ni][0]), "r"(b[ni][1]));
                        } else {
                            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                                : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[ni][0]), "r"(b[ni][1]));
                        }
                    }
                }
            }
            if constexpr (HACC) {
                #pragma unroll
                for (int mi = 0; mi < 2; mi++)
                    #pragma unroll
                    for (int ni = 0; ni < NI; ni++) {
                        float2 lo = __half22float2(*(const __half2*)&hacc[mi][ni][0]);
                        float2 hi = __half22float2(*(const __half2*)&hacc[mi][ni][1]);
                        acc[mi][ni][0] += lo.x; acc[mi][ni][1] += lo.y; acc[mi][ni][2] += hi.x; acc[mi][ni][3] += hi.y;
                    }
            }
        }
    };

    if (nk > 0) { fetch_w(kbeg); load_x(kbeg); }
    OJAS_WD_START
    for (int kt = 0; kt < nk; kt++) {
        OJAS_WD_TICK
        put_w();
        store_x();
        __syncthreads();
        if (kt + 1 < nk) { const int k1 = kbeg + (kt + 1) * GQ_BK; fetch_w(k1); load_x(k1); }
        compute();
        __syncthreads();
    }

    // C fragment reg l: token row (l/2)*8 + R, output col 2Q + (l&1)
    const bool pair = (N & 1) == 0;
    #pragma unroll
    for (int ni = 0; ni < NI; ni++) {
        const int n = n0 + wn * WNW + ni * 8 + 2 * Q;
        const float s0 = n < N ? wf0.cs(n) : 0.f, s1 = n + 1 < N ? wf0.cs(n + 1) : 0.f;
        #pragma unroll
        for (int mi = 0; mi < 2; mi++)
            #pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                int m = m0 + wm * 32 + mi * 16 + hh * 8 + R;
                if (m >= M) continue;
                float* yr = y + (long long)m * N;
                float v0 = acc[mi][ni][hh * 2] * s0, v1 = acc[mi][ni][hh * 2 + 1] * s1;
                if (ATOMIC) {
                    if (n < N)     atomicAdd(yr + n, v0);
                    if (n + 1 < N) atomicAdd(yr + n + 1, v1);
                } else if (pair && n + 1 < N) {
                    float2* p = (float2*)(yr + n);
                    if (accum) { float2 o = *p; v0 += o.x; v1 += o.y; }
                    *p = make_float2(v0, v1);
                } else {
                    if (n < N)     { if (accum) v0 += yr[n];     yr[n] = v0; }
                    if (n + 1 < N) { if (accum) v1 += yr[n + 1]; yr[n + 1] = v1; }
                }
            }
    }
}


// ---------------------------------------------------------------------------------------
// gv_core: one activation row (decode): y[n] (+)= x[0..K) . W[n, 0..K). A warp takes an output
// row, its lanes take 32-blocks of K in turn: fetch + put (the formats' own dequantisation to
// f16, into the lane's slot of shared memory), then 32 products in f32 against x (f16, read
// through the L1). No tensor core, no 64-row tile for a single row: the weights are read once,
// coalesced along K. 8 warps = 8 rows a block; K % 32 == 0.
// ---------------------------------------------------------------------------------------
template <class WF>
__device__ __forceinline__ void gv_core(const __half* x, const WF& wf0, float* y, int K, int N, int accum) {
    __shared__ __align__(16) __half slot[8][32][40];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    WF wa = wf0, wb = wf0;
    float acc = 0.f;
    __half* my = &slot[warp][lane][0];
    auto consume = [&](const WF& f, int k) {
        f.put(my);
        // a lane reads back only what it wrote, so the compiler alone has to keep the order. No
        // __syncwarp here: near the end of a row only some lanes still have a block, and a
        // warp barrier reached by a part of the warp never returns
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
                acc = fmaf(fa.x, fb.x, acc);
                acc = fmaf(fa.y, fb.y, acc);
            }
        }
        asm volatile("" ::: "memory");
    };
    if (n < N) {
        // two blocks in flight: the next block's bytes are requested before this one is used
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
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (n < N && lane == 0) y[n] = accum ? y[n] + acc : acc;
}

// Split-K: grid.z = nsplit partitions of whole 32-blocks, each adding its part into y.
#define GQ_SPLIT \
    const int z = blockIdx.z, kper = ((K / nsplit) / 32) * 32; \
    const int kbeg = z * kper, kend = (z + 1 == nsplit) ? K : kbeg + kper;

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q4(const float* x,
    const unsigned char* w4, float* y, const __half* scale, int K, int N, int accum, int M) {
    GqQ4 wf; wf.w = w4; wf.s = scale; wf.K = K;
    gq_core<GqQ4, 64, false, false, false, 8>(x, wf, y, K, N, M, accum, 0, K);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q4l(const float* x,
    const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N,
    int accum, int M) {
    GqQ4L wf; wf.w = w4; wf.qa = qa; wf.qb = qb; wf.K = K;
    gq_core<GqQ4L, 64, false, false, false, 8>(x, wf, y, K, N, M, accum, 0, K);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q4l_hb(const __half* x,
    const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N,
    int accum, int M) {
    GqQ4L wf; wf.w = w4; wf.qa = qa; wf.qb = qb; wf.K = K;
    gq_core<GqQ4L, 64, true, false, false, 8>(x, wf, y, K, N, M, accum, 0, K);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q6k(const float* x,
    const unsigned char* w6, float* y, int K, int N, int accum, int M) {
    GqQ6K wf; wf.w = w6; wf.K = K;
    gq_core<GqQ6K, 64, false, false, false, 8>(x, wf, y, K, N, M, accum, 0, K);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q8(const float* x,
    const signed char* w8, float* y, const float* scale, int K, int N, int accum, int M) {
    GqQ8 wf; wf.w = w8; wf.s = scale; wf.K = K;
    gq_core<GqQ8, 64, false, false, false, 8>(x, wf, y, K, N, M, accum, 0, K);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q8_0(const float* x,
    const unsigned char* w, float* y, int K, int N, int accum, int M) {
    GqQ80 wf; wf.w = w; wf.K = K;
    gq_core<GqQ80, 64, false, false, false, 8>(x, wf, y, K, N, M, accum, 0, K);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q4l_sk(const __half* x,
    const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N, int M, int nsplit) {
    GqQ4L wf; wf.w = w4; wf.qa = qa; wf.qb = qb; wf.K = K;
    GQ_SPLIT
    gq_core<GqQ4L, 64, true, true, false, 8>(x, wf, y, K, N, M, 1, kbeg, kend);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q8_0_sk(const __half* x,
    const unsigned char* w, float* y, int K, int N, int M, int nsplit) {
    GqQ80 wf; wf.w = w; wf.K = K;
    GQ_SPLIT
    gq_core<GqQ80, 64, true, true, false, 8>(x, wf, y, K, N, M, 1, kbeg, kend);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q6k_sk(const __half* x,
    const unsigned char* w6, float* y, int K, int N, int M, int nsplit) {
    GqQ6K wf; wf.w = w6; wf.K = K;
    GQ_SPLIT
    gq_core<GqQ6K, 64, true, true, false, 8>(x, wf, y, K, N, M, 1, kbeg, kend);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_f16_sk(const float* x,
    const __half* w, float* y, int K, int N, int M, int nsplit) {
    GqF16 wf; wf.w = w; wf.K = K;
    GQ_SPLIT
    gq_core<GqF16, 64, false, true, false, 8>(x, wf, y, K, N, M, 1, kbeg, kend);
}

// f16 partial sums (HACC): the decision models' fast path.
extern "C" __global__ void __launch_bounds__(256) gemm_mm_q4l_h(const float* x,
    const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N,
    int accum, int M) {
    GqQ4L wf; wf.w = w4; wf.qa = qa; wf.qb = qb; wf.K = K;
    gq_core<GqQ4L, 64, false, false, true, 8>(x, wf, y, K, N, M, accum, 0, K);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q8_0_h(const float* x,
    const unsigned char* w, float* y, int K, int N, int accum, int M) {
    GqQ80 wf; wf.w = w; wf.K = K;
    gq_core<GqQ80, 64, false, false, true, 8>(x, wf, y, K, N, M, accum, 0, K);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q4l_sk_h(const __half* x,
    const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N, int M, int nsplit) {
    GqQ4L wf; wf.w = w4; wf.qa = qa; wf.qb = qb; wf.K = K;
    GQ_SPLIT
    gq_core<GqQ4L, 64, true, true, true, 8>(x, wf, y, K, N, M, 1, kbeg, kend);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q8_0_sk_h(const __half* x,
    const unsigned char* w, float* y, int K, int N, int M, int nsplit) {
    GqQ80 wf; wf.w = w; wf.K = K;
    GQ_SPLIT
    gq_core<GqQ80, 64, true, true, true, 8>(x, wf, y, K, N, M, 1, kbeg, kend);
}
extern "C" __global__ void __launch_bounds__(256) gemm_mm_q5k(const float* x,
    const unsigned char* w, float* y, int K, int N, int accum, int M) {
    GqQ5K wf; wf.w = w; wf.K = K;
    gq_core<GqQ5K, 64, false, false, false, 8>(x, wf, y, K, N, M, accum, 0, K);
}

// 128-row tiles with f32 partial sums: the same products in the same order as the 64-row entries (bit for bit), the weights
// dequantised half as often. For chunks of a few hundred rows against many columns.
extern "C" __global__ void __launch_bounds__(256) gemm_mm_q4l_t128(const float* x,
    const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N,
    int accum, int M) {
    GqQ4L wf; wf.w = w4; wf.qa = qa; wf.qb = qb; wf.K = K;
    gq_core<GqQ4L, 128, false, false, false, 8>(x, wf, y, K, N, M, accum, 0, K);
}
extern "C" __global__ void __launch_bounds__(256) gemm_mm_q6k_t128(const float* x,
    const unsigned char* w, float* y, int K, int N, int accum, int M) {
    GqQ6K wf; wf.w = w; wf.K = K;
    gq_core<GqQ6K, 128, false, false, false, 8>(x, wf, y, K, N, M, accum, 0, K);
}

// 128-row tiles with f16 partial sums, for long f32 batches (video transformers): the
// weights are dequantised half as often; 4e-4 relative against the f32-accumulating entries.
extern "C" __global__ void __launch_bounds__(256) gemm_mm_q4l_wide(const float* x,
    const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N,
    int accum, int M) {
    GqQ4L wf; wf.w = w4; wf.qa = qa; wf.qb = qb; wf.K = K;
    gq_core<GqQ4L, 128, false, false, true, 8>(x, wf, y, K, N, M, accum, 0, K);
}

// Block-quantised rows unpacked to half, `out[N][K]`: a thread takes 32-runs of weights.
// grid = ceil(N * K / 32 / 256).
template <class WF>
__device__ __forceinline__ void gq_unpack(const WF& wf0, __half* out, int K, int N) {
    const long long total = (long long)N * (K >> 5), step = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += step) {
        const int n = (int)(i / (K >> 5)), k = (int)(i % (K >> 5)) * 32;
        WF wf = wf0;
        wf.fetch(n, k);
        wf.put(out + (long long)n * K + k);
    }
}
extern "C" __global__ void __launch_bounds__(256) unpack_q4l(const unsigned char* w4, __half* out,
    const __half* qa, const __half* qb, int K, int N) {
    GqQ4L wf; wf.w = w4; wf.qa = qa; wf.qb = qb; wf.K = K;
    gq_unpack(wf, out, K, N);
}
extern "C" __global__ void __launch_bounds__(256) unpack_q5k(const unsigned char* w, __half* out, int K, int N) {
    GqQ5K wf; wf.w = w; wf.K = K;
    gq_unpack(wf, out, K, N);
}
extern "C" __global__ void __launch_bounds__(256) unpack_q6k(const unsigned char* w, __half* out, int K, int N) {
    GqQ6K wf; wf.w = w; wf.K = K;
    gq_unpack(wf, out, K, N);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q5k_wide(const float* x,
    const unsigned char* w, float* y, int K, int N, int accum, int M) {
    GqQ5K wf; wf.w = w; wf.K = K;
    gq_core<GqQ5K, 128, false, false, true, 8>(x, wf, y, K, N, M, accum, 0, K);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q6k_wide(const float* x,
    const unsigned char* w, float* y, int K, int N, int accum, int M) {
    GqQ6K wf; wf.w = w; wf.K = K;
    gq_core<GqQ6K, 128, false, false, true, 8>(x, wf, y, K, N, M, accum, 0, K);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_q5k_sk(const __half* x,
    const unsigned char* w, float* y, int K, int N, int M, int nsplit) {
    GqQ5K wf; wf.w = w; wf.K = K;
    GQ_SPLIT
    gq_core<GqQ5K, 64, true, true, false, 8>(x, wf, y, K, N, M, 1, kbeg, kend);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_iq4xs(const float* x,
    const unsigned char* w, float* y, int K, int N, int accum, int M) {
    GqIQ4XS wf; wf.w = w; wf.K = K;
    gq_kv_init();
    gq_core<GqIQ4XS, 64, false, false, false, 8>(x, wf, y, K, N, M, accum, 0, K);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_iq4xs_sk(const __half* x,
    const unsigned char* w, float* y, int K, int N, int M, int nsplit) {
    GqIQ4XS wf; wf.w = w; wf.K = K;
    gq_kv_init();
    GQ_SPLIT
    gq_core<GqIQ4XS, 64, true, true, false, 8>(x, wf, y, K, N, M, 1, kbeg, kend);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_iq4nl(const float* x,
    const unsigned char* w, float* y, int K, int N, int accum, int M) {
    GqIQ4NL wf; wf.w = w; wf.K = K;
    gq_kv_init();
    gq_core<GqIQ4NL, 64, false, false, false, 8>(x, wf, y, K, N, M, accum, 0, K);
}

extern "C" __global__ void __launch_bounds__(256) gemm_mm_iq4nl_sk(const __half* x,
    const unsigned char* w, float* y, int K, int N, int M, int nsplit) {
    GqIQ4NL wf; wf.w = w; wf.K = K;
    gq_kv_init();
    GQ_SPLIT
    gq_core<GqIQ4NL, 64, true, true, false, 8>(x, wf, y, K, N, M, 1, kbeg, kend);
}
extern "C" __global__ void __launch_bounds__(256) gemv_q4l(const __half* x, const unsigned char* w4,
    float* y, const __half* qa, const __half* qb, int K, int N, int accum) {
    GqQ4L wf; wf.w = w4; wf.qa = qa; wf.qb = qb; wf.K = K;
    gv_core<GqQ4L>(x, wf, y, K, N, accum);
}
extern "C" __global__ void __launch_bounds__(256) gemv_q6k(const __half* x, const unsigned char* w,
    float* y, int K, int N, int accum) {
    GqQ6K wf; wf.w = w; wf.K = K;
    gv_core<GqQ6K>(x, wf, y, K, N, accum);
}
extern "C" __global__ void __launch_bounds__(256) gemv_q8_0(const __half* x, const unsigned char* w,
    float* y, int K, int N, int accum) {
    GqQ80 wf; wf.w = w; wf.K = K;
    gv_core<GqQ80>(x, wf, y, K, N, accum);
}
extern "C" __global__ void __launch_bounds__(256) gemv_q5k(const __half* x, const unsigned char* w,
    float* y, int K, int N, int accum) {
    GqQ5K wf; wf.w = w; wf.K = K;
    gv_core<GqQ5K>(x, wf, y, K, N, accum);
}
extern "C" __global__ void __launch_bounds__(256) gemv_iq4xs(const __half* x, const unsigned char* w,
    float* y, int K, int N, int accum) {
    GqIQ4XS wf; wf.w = w; wf.K = K;
    gq_kv_init();
    gv_core<GqIQ4XS>(x, wf, y, K, N, accum);
}
extern "C" __global__ void __launch_bounds__(256) gemv_iq4nl(const __half* x, const unsigned char* w,
    float* y, int K, int N, int accum) {
    GqIQ4NL wf; wf.w = w; wf.K = K;
    gq_kv_init();
    gv_core<GqIQ4NL>(x, wf, y, K, N, accum);
}
// ---------------------------------------------------------------------------------------
// `gemv_q4l` for tall K: a lane takes two consecutive 32-blocks (32 contiguous bytes of nibbles, the scales as 4-byte loads)
// and four rows to a warp share its activation loads, so that eight loads of 16 bytes are in flight a lane. The f32 sums are
// added in another order than `gemv_q4l`'s. K % 64 == 0; grid ceil(N / 32).
// ---------------------------------------------------------------------------------------
__device__ __forceinline__ void gq4_block(float& acc, const uint4& b, const uint4* xv, __half2 a2, __half2 c2) {
    const __half2 k1024 = __floats2half2_rn(1024.f, 1024.f);
    const unsigned wd[4] = {b.x, b.y, b.z, b.w};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const __half2* xh = (const __half2*)&xv[i];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned h = gq_nib2h((wd[i] >> (8 * j)) & 0xffu);
            __half2 q = __hsub2(*(const __half2*)&h, k1024);
            float2 f = __half22float2(__hfma2(q, a2, c2)), g = __half22float2(xh[j]);
            acc = fmaf(f.x, g.x, acc);
            acc = fmaf(f.y, g.y, acc);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) gemv_q4l4(const __half* x, const unsigned char* w4, float* y,
    const __half* qa, const __half* qb, int K, int N, int accum) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 4;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k0 = lane * 64; k0 < K; k0 += 2048) {
        uint4 b[4][2]; unsigned sa[4], sb[4];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int n = min(n0 + r, N - 1);
            const uint4* p = (const uint4*)(w4 + (long long)n * (K >> 1) + (k0 >> 1));
            b[r][0] = p[0]; b[r][1] = p[1];
            const long long bi = (long long)n * (K >> 5) + (k0 >> 5);
            sa[r] = *(const unsigned*)(qa + bi); sb[r] = *(const unsigned*)(qb + bi);
        }
        const uint4* xp = (const uint4*)(x + k0);
        uint4 xv[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) xv[i] = __ldg(xp + i);
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const unsigned short ha = (unsigned short)(sa[r] >> (16 * h)), hb = (unsigned short)(sb[r] >> (16 * h));
                gq4_block(acc[r], b[r][h], xv + 4 * h, __half2half2(*(const __half*)&ha), __half2half2(*(const __half*)&hb));
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        float v = acc[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (n0 + r < N && lane == 0) y[n0 + r] = accum ? y[n0 + r] + v : v;
    }
}

// ---------------------------------------------------------------------------------------
// GGML Q6_K relaid in planes for the one-row matvecs: ql[N][K/2] (weight l of a 32-run in byte l/2, low nibble for even
// l), qh[N][K/4] (two bits, weight l in byte l/4 at 2 (l & 3)), sc[N][K/16] (the run's two int8 scales), d[N][K/256]
// (f16), one buffer with the planes one after the other. A 32-run is then 16 + 8 + 2 bytes at aligned addresses
// where the file's blocks (210 bytes, two-byte aligned) take 32 loads of two bytes. The weights are the same.
// ---------------------------------------------------------------------------------------
struct GqQ6P {
    const unsigned char* w; int K; int N;
    uint4 ql; uint2 qh; unsigned short sc; float sc0, sc1;
    __device__ __forceinline__ void fetch(int n, int k) {
        const int run = k >> 5;
        const unsigned char* base_qh = w + (long long)N * (K >> 1);
        const unsigned char* base_sc = base_qh + (long long)N * (K >> 2);
        const unsigned char* base_d = base_sc + (long long)N * (K >> 4);
        ql = *(const uint4*)(w + (long long)n * (K >> 1) + 16 * run);
        qh = *(const uint2*)(base_qh + (long long)n * (K >> 2) + 8 * run);
        const unsigned short s = *(const unsigned short*)(base_sc + (long long)n * (K >> 4) + 2 * run);
        const float dq = __half2float(*(const __half*)(base_d + ((long long)n * (K >> 8) + (k >> 8)) * 2));
        sc0 = dq * (float)(signed char)(s & 0xff);
        sc1 = dq * (float)(signed char)(s >> 8);
    }
    __device__ __forceinline__ void put(__half* d) const {
        unsigned o[16];
        const unsigned wq[4] = {ql.x, ql.y, ql.z, ql.w};
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const unsigned h16 = ((i < 2 ? qh.x : qh.y) >> (16 * (i & 1))) & 0xffffu;
            const float sc = i < 2 ? sc0 : sc1;
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                const unsigned lo = (wq[i] >> (8 * p)) & 15u, hi = (wq[i] >> (8 * p + 4)) & 15u;
                const unsigned f0 = (h16 >> (4 * p)) & 3u, f1 = (h16 >> (4 * p + 2)) & 3u;
                const float v0 = sc * (float)((int)(lo | (f0 << 4)) - 32), v1 = sc * (float)((int)(hi | (f1 << 4)) - 32);
                __half2 hv = __floats2half2_rn(v0, v1);
                o[4 * i + p] = *(unsigned*)&hv;
            }
        }
        gq_put32(d, o);
    }
    __device__ __forceinline__ float cs(int) const { return 1.f; }
};
extern "C" __global__ void __launch_bounds__(256) gemv_q6p(const __half* x, const unsigned char* w, float* y, int K, int N, int accum) {
    GqQ6P wf; wf.w = w; wf.K = K; wf.N = N;
    gv_core<GqQ6P>(x, wf, y, K, N, accum);
}
// The file's blocks to the planes: a thread a super-block. grid ceil(N * K / 256 / 256).
extern "C" __global__ void __launch_bounds__(256) gq_q6_planes(const unsigned char* in, unsigned char* out, int K, int N) {
    const long long total = (long long)N * (K >> 8);
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int row = (int)(t / (K >> 8)), sb = (int)(t % (K >> 8));
    const unsigned char* b = in + t * 210;
    unsigned char* oql = out + (long long)row * (K >> 1);
    unsigned char* oqh = out + (long long)N * (K >> 1) + (long long)row * (K >> 2);
    unsigned char* osc = out + (long long)N * (K >> 1) + (long long)N * (K >> 2) + (long long)row * (K >> 4);
    unsigned char* od = out + (long long)N * (K >> 1) + (long long)N * (K >> 2) + (long long)N * (K >> 4) + t * 2;
    od[0] = b[208]; od[1] = b[209];
    for (int h = 0; h < 2; h++)
        for (int q = 0; q < 4; q++) {
            const int run = sb * 8 + h * 4 + q;
            osc[2 * run] = b[192 + 8 * h + 2 * q];
            osc[2 * run + 1] = b[192 + 8 * h + 2 * q + 1];
            for (int l = 0; l < 32; l += 2) {
                const unsigned char n0 = (b[64 * h + (q & 1) * 32 + l] >> (4 * (q >> 1))) & 15;
                const unsigned char n1 = (b[64 * h + (q & 1) * 32 + l + 1] >> (4 * (q >> 1))) & 15;
                oql[16 * run + l / 2] = n0 | (n1 << 4);
            }
            for (int l = 0; l < 32; l += 4) {
                unsigned char v = 0;
                for (int e = 0; e < 4; e++) v |= (((b[128 + 32 * h + l + e] >> (2 * q)) & 3) << (2 * e));
                oqh[8 * run + l / 4] = v;
            }
        }
}
// The same sums with the weights dequantised in half precision (scale rounded to f16, a product of it and q - 32 in f16:
// a rounding more than `gemv_q6p`), no shared-memory round trip and two rows to a warp. grid ceil(N / 16).
__device__ __forceinline__ void gq6_run(float& acc, const uint4& qv, const uint2& qh, __half2 s0, __half2 s1, const uint4* xv) {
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
extern "C" __global__ void __launch_bounds__(256) gemv_q6pf(const __half* x, const unsigned char* w, float* y, int K, int N, int accum) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    const unsigned char* ql = w;
    const unsigned char* qh = w + (long long)N * (K >> 1);
    const unsigned char* sc = qh + (long long)N * (K >> 2);
    const unsigned char* dd = sc + (long long)N * (K >> 4);
    float acc[2] = {0.f, 0.f};
    for (int k0 = lane * 64; k0 < K; k0 += 2048) {
        uint4 q[2][2]; uint2 h[2][2]; unsigned s[2]; unsigned short d[2];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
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
        for (int r = 0; r < 2; r++) {
            const float dq = __half2float(*(const __half*)&d[r]);
            #pragma unroll
            for (int t = 0; t < 2; t++) {
                const signed char* sb = (const signed char*)&s[r] + 2 * t;
                __half2 s0 = __half2half2(__float2half(dq * (float)sb[0])), s1 = __half2half2(__float2half(dq * (float)sb[1]));
                gq6_run(acc[r], q[r][t], h[r][t], s0, s1, xv + 4 * t);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        float v = acc[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (n0 + r < N && lane == 0) y[n0 + r] = accum ? y[n0 + r] + v : v;
    }
}

// ---------------------------------------------------------------------------------------
// The matvec of several activation rows (2 to 8: a verify of drafted tokens, sequences decoded side by side): the weights of a
// row are read and dequantised once, every activation row gets its own f32 sum in the order of `gv_core`'s, so a row's answer is
// the bit-for-bit answer of the one-row matvec. x holds the rows as f16, `K` apart; y the answers `N` apart.
// ---------------------------------------------------------------------------------------
template <class WF, int NR>
__device__ __forceinline__ void gv_rows(const __half* x, const WF& wf0, int n, int K, __half* my, int lane, int M, float* acc) {
    WF wa = wf0, wb = wf0;
    #pragma unroll
    for (int r = 0; r < NR; r++) acc[r] = 0.f;
    auto consume = [&](const WF& f, int k) {
        f.put(my);
        asm volatile("" ::: "memory");
        const uint4* wv = (const uint4*)my;
        uint4 a[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) a[i] = wv[i];
        asm volatile("" ::: "memory");
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            if (r < M) {
                const uint4* xv = (const uint4*)(x + (size_t)r * K + k);
                float s = acc[r];
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    uint4 b = __ldg(xv + i);
                    const __half2* ah = (const __half2*)&a[i];
                    const __half2* bh = (const __half2*)&b;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        float2 fa = __half22float2(ah[j]), fb = __half22float2(bh[j]);
                        s = fmaf(fa.x, fb.x, s);
                        s = fmaf(fa.y, fb.y, s);
                    }
                }
                acc[r] = s;
            }
        }
    };
    int k = lane * 32;
    if (k < K) wa.fetch(n, k);
    for (; k < K; k += 2048) {
        const int k2 = k + 1024, k3 = k + 2048;
        if (k2 < K) wb.fetch(n, k2);
        consume(wa, k);
        if (k3 < K) wa.fetch(n, k3);
        if (k2 < K) consume(wb, k2);
    }
    #pragma unroll
    for (int r = 0; r < NR; r++) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], o);
    }
}
template <class WF, int NR>
__device__ __forceinline__ void gvr_main(const __half* x, const WF& wf, float* y, int K, int N, int accum, int M) {
    __shared__ __align__(16) __half slot[8][32][40];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n < N) {
        float acc[NR];
        gv_rows<WF, NR>(x, wf, n, K, &slot[warp][lane][0], lane, M, acc);
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < NR; r++)
                if (r < M) y[(size_t)r * N + n] = accum ? y[(size_t)r * N + n] + acc[r] : acc[r];
        }
    }
}
#define GVR_ENTRIES(NR) \
extern "C" __global__ void __launch_bounds__(256) gvr##NR##_q4l(const __half* x, const unsigned char* w4, float* y, const __half* qa, const __half* qb, int K, int N, int accum, int M) { \
    GqQ4L wf; wf.w = w4; wf.qa = qa; wf.qb = qb; wf.K = K; gvr_main<GqQ4L, NR>(x, wf, y, K, N, accum, M); } \
extern "C" __global__ void __launch_bounds__(256) gvr##NR##_q6k(const __half* x, const unsigned char* w, float* y, int K, int N, int accum, int M) { \
    GqQ6K wf; wf.w = w; wf.K = K; gvr_main<GqQ6K, NR>(x, wf, y, K, N, accum, M); } \
extern "C" __global__ void __launch_bounds__(256) gvr##NR##_q6p(const __half* x, const unsigned char* w, float* y, int K, int N, int accum, int M) { \
    GqQ6P wf; wf.w = w; wf.K = K; wf.N = N; gvr_main<GqQ6P, NR>(x, wf, y, K, N, accum, M); } \
extern "C" __global__ void __launch_bounds__(256) gvr##NR##_q8_0(const __half* x, const unsigned char* w, float* y, int K, int N, int accum, int M) { \
    GqQ80 wf; wf.w = w; wf.K = K; gvr_main<GqQ80, NR>(x, wf, y, K, N, accum, M); } \
extern "C" __global__ void __launch_bounds__(256) gvr##NR##_q5k(const __half* x, const unsigned char* w, float* y, int K, int N, int accum, int M) { \
    GqQ5K wf; wf.w = w; wf.K = K; gvr_main<GqQ5K, NR>(x, wf, y, K, N, accum, M); }
GVR_ENTRIES(2)
GVR_ENTRIES(4)
GVR_ENTRIES(8)

// ---------------------------------------------------------------------------------------
// One launch for the one-row matvecs of up to three weights that share their input and may differ in
// format (q, k and v of a file whose v is Q6_K): block ranges are handed to the parts in turn, each part's
// rows go to `y` from its own offset. The sums are those of `gemv_*`. Formats: 0 Q4L, 1 Q6_K, 2 Q8_0, 3 Q5_K, 4 Q6_K in planes.
// ---------------------------------------------------------------------------------------
// one output row by one warp: the arithmetic of `gv_core`
template <class WF>
__device__ __forceinline__ float gv_row_g(const __half* x, const WF& wf0, int n, int K, __half* my, int lane) {
    WF wa = wf0, wb = wf0;
    float acc = 0.f;
    auto consume = [&](const WF& f, int k) {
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
                acc = fmaf(fa.x, fb.x, acc);
                acc = fmaf(fa.y, fb.y, acc);
            }
        }
        asm volatile("" ::: "memory");
    };
    int k = lane * 32;
    if (k < K) wa.fetch(n, k);
    for (; k < K; k += 2048) {
        const int k2 = k + 1024, k3 = k + 2048;
        if (k2 < K) wb.fetch(n, k2);
        consume(wa, k);
        if (k3 < K) wa.fetch(n, k3);
        if (k2 < K) consume(wb, k2);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}
template <class WF>
__device__ __forceinline__ void gv_run(const __half* x, const WF& wf0, float* y, int K, int N, int accum, int rb, __half (*slot)[32][40]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = rb * 8 + warp;
    if (n < N) {
        const float acc = gv_row_g<WF>(x, wf0, n, K, &slot[warp][lane][0], lane);
        if (lane == 0) y[n] = accum ? y[n] + acc : acc;
    }
}
__device__ __forceinline__ void gvm_part(const __half* x, float* y, const unsigned char* w, const __half* qa, const __half* qb,
                                         int fmt, int K, int N, int accum, int rb, __half (*slot)[32][40]) {
    if (fmt == 0) { GqQ4L wf; wf.w = w; wf.qa = qa; wf.qb = qb; wf.K = K; gv_run<GqQ4L>(x, wf, y, K, N, accum, rb, slot); }
    else if (fmt == 1) { GqQ6K wf; wf.w = w; wf.K = K; gv_run<GqQ6K>(x, wf, y, K, N, accum, rb, slot); }
    else if (fmt == 2) { GqQ80 wf; wf.w = w; wf.K = K; gv_run<GqQ80>(x, wf, y, K, N, accum, rb, slot); }
    else if (fmt == 4) { GqQ6P wf; wf.w = w; wf.K = K; wf.N = N; gv_run<GqQ6P>(x, wf, y, K, N, accum, rb, slot); }
    else { GqQ5K wf; wf.w = w; wf.K = K; gv_run<GqQ5K>(x, wf, y, K, N, accum, rb, slot); }
}
extern "C" __global__ void __launch_bounds__(256) gvm(const __half* x, float* y,
    const unsigned char* w0, const __half* a0, const __half* b0,
    const unsigned char* w1, const __half* a1, const __half* b1,
    const unsigned char* w2, const __half* a2, const __half* b2,
    int K, int f0, int f1, int f2, int n0, int n1, int n2) {
    __shared__ __align__(16) __half slot[8][32][40];
    int rb = blockIdx.x;
    const int r0 = (n0 + 7) >> 3, r1 = (n1 + 7) >> 3;
    if (rb < r0) { gvm_part(x, y, w0, a0, b0, f0, K, n0, 0, rb, slot); return; }
    rb -= r0;
    if (rb < r1) { gvm_part(x, y + n0, w1, a1, b1, f1, K, n1, 0, rb, slot); return; }
    rb -= r1;
    gvm_part(x, y + n0 + n1, w2, a2, b2, f2, K, n2, 0, rb, slot);
}

// The feed-forward gate in the matvec of its stacked `[gate; up]` rows: a block takes four gate rows and the four up rows
// that go with them (a warp a row, as `gemv_*`) and writes `act(gate) * up` as f32 and f16, silu for `act` 0, gelu (tanh form)
// else: the sums of `gemv_*`, the arithmetic of `dk_glu_f`.
template <class WF>
__device__ __forceinline__ void gvu_main(const __half* x, const WF& wf, float* mid, __half* midh, int K, int ffn, int act) {
    __shared__ __align__(16) __half slot[8][32][40];
    __shared__ float gu[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 4 + (warp & 3);
    float acc = 0.f;
    if (idx < ffn) acc = gv_row_g<WF>(x, wf, idx + (warp >> 2) * ffn, K, &slot[warp][lane][0], lane);
    if (lane == 0) gu[warp] = acc;
    __syncthreads();
    if (threadIdx.x < 4) {
        const int i = blockIdx.x * 4 + threadIdx.x;
        if (i < ffn) {
            const float g = gu[threadIdx.x];
            const float a = (act == 0) ? g / (1.0f + expf(-g))
                                       : 0.5f * g * (1.0f + tanhf(0.7978845608028654f * g * (1.0f + 0.044715f * g * g)));
            const float v = a * gu[4 + threadIdx.x];
            mid[i] = v; midh[i] = __float2half(v);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) gvu_q4l(const __half* x, const unsigned char* w4, float* mid, __half* midh,
    const __half* qa, const __half* qb, int K, int ffn, int act) {
    GqQ4L wf; wf.w = w4; wf.qa = qa; wf.qb = qb; wf.K = K;
    gvu_main<GqQ4L>(x, wf, mid, midh, K, ffn, act);
}
extern "C" __global__ void __launch_bounds__(256) gvu_q8_0(const __half* x, const unsigned char* w, float* mid, __half* midh, int K, int ffn, int act) {
    GqQ80 wf; wf.w = w; wf.K = K;
    gvu_main<GqQ80>(x, wf, mid, midh, K, ffn, act);
}
extern "C" __global__ void __launch_bounds__(256) gvu_q5k(const __half* x, const unsigned char* w, float* mid, __half* midh, int K, int ffn, int act) {
    GqQ5K wf; wf.w = w; wf.K = K;
    gvu_main<GqQ5K>(x, wf, mid, midh, K, ffn, act);
}

// GGUF Q4_K and Q5_0 read in place, and f16 weights, each with f32 or f16 (`_h`) partial sums.
#define GQ_PLAIN(NAME, WF, HACC) \
extern "C" __global__ void __launch_bounds__(256) NAME(const float* x, const unsigned char* w, float* y, \
    int K, int N, int accum, int M) { \
    WF wf; wf.w = (decltype(wf.w))w; wf.K = K; \
    gq_core<WF, 64, false, false, HACC, 8>(x, wf, y, K, N, M, accum, 0, K); \
}
GQ_PLAIN(gemm_mm_q4k, GqQ4K, false)
GQ_PLAIN(gemm_mm_q4k_h, GqQ4K, true)
GQ_PLAIN(gemm_mm_q5_0, GqQ50, false)
GQ_PLAIN(gemm_mm_q5_0_h, GqQ50, true)
GQ_PLAIN(gemm_mm_q6k_h, GqQ6K, true)
GQ_PLAIN(gemm_mm_f16w, GqF16, false)

// Expert-grouped GEMMs. The rows of x and y are grouped by expert: expert e owns rows
// offs[e]..offs[e+1], multiplies them by its matrix (ebytes past the previous one), and
// grid.z = expert. grid.y covers the largest group; blocks past a group's rows return.
#define GQ_MOE(NAME, WF, HACC) \
extern "C" __global__ void __launch_bounds__(256) NAME(const float* x, const unsigned char* w, float* y, \
    const int* offs, int K, int N, unsigned ebytes) { \
    const int e = blockIdx.z, r0 = offs[e], m = offs[e + 1] - r0; \
    if (m <= 0) return; \
    WF wf; wf.w = (decltype(wf.w))(w + (unsigned long long)e * ebytes); wf.K = K; \
    gq_core<WF, 64, false, false, HACC, 8>(x + (long long)r0 * K, wf, y + (long long)r0 * N, K, N, m, 0, 0, K); \
}
GQ_MOE(gemm_moe_q4k, GqQ4K, false)
GQ_MOE(gemm_moe_q4k_h, GqQ4K, true)
GQ_MOE(gemm_moe_q5_0, GqQ50, false)
GQ_MOE(gemm_moe_q5_0_h, GqQ50, true)
GQ_MOE(gemm_moe_q6k, GqQ6K, false)
GQ_MOE(gemm_moe_q6k_h, GqQ6K, true)
GQ_MOE(gemm_moe_q8_0, GqQ80, false)
GQ_MOE(gemm_moe_q8_0_h, GqQ80, true)
"#;

pub const NAMES: &[&str] = &[
    "gemm_mm_q4",
    "gemm_mm_q4l",
    "gemm_mm_q4l_hb",
    "gemm_mm_q6k",
    "gemm_mm_q8",
    "gemm_mm_q8_0",
    "gemm_mm_q4l_sk",
    "gemm_mm_q8_0_sk",
    "gemm_mm_q6k_sk",
    "gemm_mm_f16_sk",
    "gemm_mm_q4l_h",
    "gemm_mm_q8_0_h",
    "gemm_mm_q4l_sk_h",
    "gemm_mm_q8_0_sk_h",
    "gemv_q4l", "gemv_q6k", "gemv_q8_0", "gemv_q5k", "gemv_iq4xs", "gemv_iq4nl",
    "gemm_mm_q4l_t128", "gemm_mm_q6k_t128", "gvr2_q4l", "gvr2_q6k", "gvr2_q6p", "gvr2_q8_0", "gvr2_q5k", "gvr4_q4l", "gvr4_q6k", "gvr4_q6p", "gvr4_q8_0", "gvr4_q5k", "gvr8_q4l", "gvr8_q6k", "gvr8_q6p", "gvr8_q8_0", "gvr8_q5k",
    "gvm", "gemv_q4l4", "gemv_q6p", "gemv_q6pf", "gq_q6_planes", "gvu_q4l", "gvu_q8_0", "gvu_q5k",
    "gemm_mm_q5k",
    "gemm_mm_q5k_sk", "unpack_q4l", "unpack_q5k", "unpack_q6k", "gemm_mm_q4l_wide", "gemm_mm_q5k_wide", "gemm_mm_q6k_wide",
    "gemm_mm_iq4xs",
    "gemm_mm_iq4xs_sk",
    "gemm_mm_iq4nl",
    "gemm_mm_iq4nl_sk",
    "gemm_mm_q4k",
    "gemm_mm_q4k_h",
    "gemm_mm_q5_0",
    "gemm_mm_q5_0_h",
    "gemm_mm_q6k_h",
    "gemm_mm_f16w",
    "gemm_moe_q4k",
    "gemm_moe_q4k_h",
    "gemm_moe_q5_0",
    "gemm_moe_q5_0_h",
    "gemm_moe_q6k",
    "gemm_moe_q6k_h",
    "gemm_moe_q8_0",
    "gemm_moe_q8_0_h",
];
