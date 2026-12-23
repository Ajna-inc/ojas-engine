//! NVFP4 matmuls for compute capability 12.0 (`sm_120a`): 4-bit floats (E2M1) with an 8-bit
//! unsigned scale (UE4M3) for every 16 values and an f32 scale a tensor.
//!
//! Weights and rounded activations share one storage, "lines" being rows of W or tokens:
//!
//! - codes `[64 lines][step of 256 values][8 slices of 32][64 lines][16 B]`, low nibble first
//! - scales `[64 lines][step][64 lines][16 B]`, one for 16 values
//!
//! Eight neighbouring lines of a slice fill one 128-byte row of shared memory, so a matrix load
//! touches every bank once; with whole lines 128 bytes apart the prefill ran at half the speed.
//!
//! - `nv4_*_quant`, `nv4_*_half`: a step before a matmul (`plain`: none) that leaves its result as
//!   codes and scales, with the tensor's static input scale, or as f16.
//! - `nv4_gemm`: many rows, both sides NVFP4, scales applied in the tensor unit.
//! - `nv4_few8`, `nv4_few16`: up to 8 or 16 rows, activations in f16, weights exact in f16. A row's result has the
//!   same bits however many run together.
/// The `step` kernels that end in a matmul's activations, leaving them as f16 for `nv4_few*`.
pub const STEP_NAMES: &[&str] = &["nv4_gdn_step", "nv4_gdn_step_keep", "nv4_attn_step"];

/// Their source is that of `kernels::step` with other stores.
pub fn step_body() -> String {
    use super::step;
    let cut = |s: &str, from: &str, to: &str| {
        let at = s.find(from).unwrap_or_else(|| panic!("no '{from}'"));
        format!("{}{}", &s[..at], &s[at + s[at..].find(to).unwrap_or_else(|| panic!("no '{to}'"))..])
    };
    let body = cut(step::BODY, "// pq_store_quad for two values a lane", "// RMSNorm of a row of d values");
    let body = cut(&body, "// RMSNorm of a row of d values", "// Causal attention, online softmax");
    let body = cut(&body, "// The state and the taps after the first seg[4] rows", "// A head vector's values 2")
        .replace("pq_store_quad<2>(", "nv_store_quad(").replace("pq_store_two(", "nv_store_two(");
    let named = [("void __launch_bounds__(1024) gdn_step(", "void __launch_bounds__(1024) nv4_gdn_step("),
                 ("void __launch_bounds__(1024) gdn_step_keep(", "void __launch_bounds__(1024) nv4_gdn_step_keep("),
                 ("void __launch_bounds__(768) q35_attn_step_h(", "void __launch_bounds__(768) nv4_attn_step(")];
    let body = named.iter().fold(body, |b, (from, to)| { assert_eq!(b.matches(from).count(), 1, "{from}"); b.replace(from, to) });
    format!("{}\n{STORES}\n{body}", step::shared())
}

const STORES: &str = r#"
__device__ __forceinline__ unsigned nv_h2(float a, float b) {
    __half2 h = __halves2half2(__float2half_rn(fminf(fmaxf(a, -65504.f), 65504.f)), __float2half_rn(fminf(fmaxf(b, -65504.f), 65504.f)));
    return *(unsigned*)&h;
}
__device__ __forceinline__ void nv_store_quad(const float* v, bool in, long long b, signed char* hi, signed char*, float2*) {
    if (in) ((uint2*)(hi + b * 64))[threadIdx.x & 7] = make_uint2(nv_h2(v[0], v[1]), nv_h2(v[2], v[3]));
}
__device__ __forceinline__ void nv_store_two(float v0, float v1, long long b, signed char* hi, signed char*, float2*) {
    ((unsigned*)(hi + b * 64))[threadIdx.x & 15] = nv_h2(v0, v1);
}
"#;

pub const NAMES: &[&str] = &[
    "nv4_plain_half", "nv4_norm_half", "nv4_swiglu_half", "nv4_gate_half", "nv4_gated_norm_half",
    "nv4_plain_quant", "nv4_norm_quant", "nv4_swiglu_quant", "nv4_gate_quant", "nv4_gated_norm_quant",
    "nv4_gemm", "nv4_few8", "nv4_few16", "nv4_few16_4",
];

/// Shared memory of an `nv4_gemm` block: two buffers of 256 lines x 128 B of codes and 16 B of scales.
pub const GEMM_SHARED: u32 = 2 * 256 * (128 + 16);

pub const BODY: &str = r#"
#define NV_GL 64
__device__ __forceinline__ float nv_ue4m3(unsigned b) { return __uint_as_float(b << 20) * 0x1p120f; }

__device__ __forceinline__ __half nv_h(float v) { return __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f)); }
__device__ __forceinline__ unsigned nv_h2(float a, float b) { __half2 h = __halves2half2(nv_h(a), nv_h(b)); return *(unsigned*)&h; }

// Sixteen activations, number `k` of `line`, for the matmul that follows. Q: codes and scales, with
// scale = largest of 16 / 6, times the tensor's input scale gs, rounded to UE4M3. Else f16 rows.
template <bool Q>
__device__ __forceinline__ void nv_put(const float* v, int line, int k, int K, unsigned char* codes, unsigned char* scales, float gs) {
    if (!Q) {
        uint4* o = (uint4*)(codes + ((size_t)line * K + k * 16) * 2);
        #pragma unroll
        for (int i = 0; i < 2; i++) { const float* a = v + 8 * i; o[i] = make_uint4(nv_h2(a[0], a[1]), nv_h2(a[2], a[3]), nv_h2(a[4], a[5]), nv_h2(a[6], a[7])); }
        return;
    }
    float mx = 0;
    #pragma unroll
    for (int j = 0; j < 16; j++) mx = fmaxf(mx, fabsf(v[j]));
    float s = mx * gs * (1.f / 6); unsigned short sc;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(sc) : "f"(s));
    unsigned b = sc & 127; if (!b) b = 1;
    float r = gs / nv_ue4m3(b);
    unsigned out[2] = {0, 0};
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned short c;
        asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u16.u8 %0, q;}" : "=h"(c) : "f"(v[2 * j + 1] * r), "f"(v[2 * j] * r));
        out[j >> 2] |= (unsigned)(c & 255) << (j & 3) * 8;
    }
    size_t st = (size_t)(line / NV_GL) * (K / 256) + k / 16; int ln = line % NV_GL;
    ((uint2*)(codes + (st * 8 + k % 16 / 2) * NV_GL * 16 + ln * 16))[k & 1] = make_uint2(out[0], out[1]);
    scales[st * NV_GL * 16 + ln * 16 + k % 16] = (unsigned char)b;
}
struct Nv16 { float4 q[4]; };
__device__ __forceinline__ Nv16 nv_get(const float* p) {
    Nv16 r;
    #pragma unroll
    for (int j = 0; j < 4; j++) r.q[j] = ((const float4*)p)[j];
    return r;
}
__device__ __forceinline__ void nv_flat(float* v, const Nv16& a) {
    #pragma unroll
    for (int j = 0; j < 4; j++) { v[4 * j] = a.q[j].x; v[4 * j + 1] = a.q[j].y; v[4 * j + 2] = a.q[j].z; v[4 * j + 3] = a.q[j].w; }
}

// The steps before a matmul, each writing what the matmul reads. A thread has 16 values.
// x as it is; 1-D over M * K / 16
template <bool Q>
__device__ __forceinline__ void nv_plain(const float* x, unsigned char* codes, unsigned char* scales, int K, int M, float gs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; const int line = i / (K / 16);
    if (line >= M) return;
    float v[16]; nv_flat(v, nv_get(x + (size_t)i * 16));
    nv_put<Q>(v, line, i % (K / 16), K, codes, scales, gs);
}
// rmsnorm; grid M, block d / 16
template <bool Q>
__device__ __forceinline__ void nv_norm(const float* x, const float* w, unsigned char* codes, unsigned char* scales, int d, float eps, float gs) {
    __shared__ float part[32];
    const int t = threadIdx.x, m = blockIdx.x;
    const Nv16 a = nv_get(x + (size_t)m * d + t * 16), c = nv_get(w + t * 16);
    float v[16], g[16], s = 0; nv_flat(v, a); nv_flat(g, c);
    #pragma unroll
    for (int i = 0; i < 16; i++) s += v[i] * v[i];
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_down_sync(~0u, s, o);
    if (!(t & 31)) part[t >> 5] = s;
    __syncthreads();
    float all = 0;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) all += part[i];
    const float inv = rsqrtf(all / (float)d + eps);
    #pragma unroll
    for (int i = 0; i < 16; i++) v[i] = v[i] * inv * g[i];
    nv_put<Q>(v, m, t, d, codes, scales, gs);
}
// silu(gate) * up from rows [gate | up]; 1-D over M * ffn / 16
template <bool Q>
__device__ __forceinline__ void nv_swiglu(const float* gu, unsigned char* codes, unsigned char* scales, int ffn, int M, float gs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; const int line = i / (ffn / 16), k = i % (ffn / 16);
    if (line >= M) return;
    const float* p = gu + (size_t)line * 2 * ffn + k * 16;
    const Nv16 a = nv_get(p), c = nv_get(p + ffn);
    float v[16], u[16]; nv_flat(v, a); nv_flat(u, c);
    #pragma unroll
    for (int j = 0; j < 16; j++) v[j] = v[j] / (1.f + expf(-v[j])) * u[j];
    nv_put<Q>(v, line, k, ffn, codes, scales, gs);
}
// attention * sigmoid(gate), the gate being each head's second half in `qf`; 1-D over M * qdim / 16
template <bool Q>
__device__ __forceinline__ void nv_gate(const float* at, const float* qf, unsigned char* codes, unsigned char* scales, int hd, int qdim, int M, int qs, float gs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; const int line = i / (qdim / 16), k = i % (qdim / 16), h = k * 16 / hd;
    if (line >= M) return;
    const Nv16 a = nv_get(at + (size_t)i * 16), c = nv_get(qf + (size_t)line * qs + h * 2 * hd + hd + k * 16 % hd);
    float v[16], u[16]; nv_flat(v, a); nv_flat(u, c);
    #pragma unroll
    for (int j = 0; j < 16; j++) v[j] = v[j] / (1.f + expf(-u[j]));
    nv_put<Q>(v, line, k, qdim, codes, scales, gs);
}
// a norm over each head of 128, times silu(z), z in rows zs apart; 1-D over M * rs / 16
template <bool Q>
__device__ __forceinline__ void nv_gated_norm(const float* x, const float* w, const float* z, unsigned char* codes, unsigned char* scales,
                                              float eps, int rs, int zs, int M, float gs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; const int line = i / (rs / 16), k = i % (rs / 16);
    float v[16] = {}, g[16] = {}, u[16] = {}, s = 0;
    if (line < M) { const Nv16 a = nv_get(x + (size_t)i * 16), c = nv_get(w + k % 8 * 16), e = nv_get(z + (size_t)line * zs + k * 16); nv_flat(v, a); nv_flat(g, c); nv_flat(u, e); }
    #pragma unroll
    for (int j = 0; j < 16; j++) s += v[j] * v[j];
    #pragma unroll
    for (int o = 1; o < 8; o += o) s += __shfl_xor_sync(~0u, s, o);
    if (line >= M) return;
    const float inv = rsqrtf(s / 128.f + eps);
    #pragma unroll
    for (int j = 0; j < 16; j++) v[j] = v[j] * inv * g[j] * (u[j] / (1.f + expf(-u[j])));
    nv_put<Q>(v, line, k, rs, codes, scales, gs);
}
#define NV_STEPS(S, Q) \
extern "C" __global__ void nv4_plain_##S(const float* x, unsigned char* c, unsigned char* s, int K, int M, float gs) { nv_plain<Q>(x, c, s, K, M, gs); } \
extern "C" __global__ void nv4_norm_##S(const float* x, const float* w, unsigned char* c, unsigned char* s, int d, float eps, float gs) { nv_norm<Q>(x, w, c, s, d, eps, gs); } \
extern "C" __global__ void nv4_swiglu_##S(const float* gu, unsigned char* c, unsigned char* s, int ffn, int M, float gs) { nv_swiglu<Q>(gu, c, s, ffn, M, gs); } \
extern "C" __global__ void nv4_gate_##S(const float* at, const float* qf, unsigned char* c, unsigned char* s, int hd, int qdim, int M, int qs, float gs) { nv_gate<Q>(at, qf, c, s, hd, qdim, M, qs, gs); } \
extern "C" __global__ void nv4_gated_norm_##S(const float* x, const float* w, const float* z, unsigned char* c, unsigned char* s, float eps, int rs, int zs, int M, float gs) { nv_gated_norm<Q>(x, w, z, c, s, eps, rs, zs, M, gs); }
NV_STEPS(half, false)
NV_STEPS(quant, true)

__device__ __forceinline__ void nv_ldm(unsigned* r, unsigned p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p));
}
// 16 rows x 8 tokens x 64 values; TA, TB: the lanes of a quad that supply the scales
template <int TA, int TB>
__device__ __forceinline__ void nv_mma(float* d, const unsigned* a, const unsigned* b, unsigned sa, unsigned sb) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, %12}, %11, {0, %13};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(TA), "n"(TB));
}

// A block: 128 rows of W x 128 tokens, 16 warps of 32 x 32. Two buffers in shared memory, one
// filled while the other is used. Tokens beyond M in the last tile are computed and not written.
#define NV_LINES 256
#define NV_BUF (NV_LINES * 128)
extern "C" __global__ void __launch_bounds__(512, 1) nv4_gemm(const unsigned char* W, const unsigned char* SW, const float* rowScale,
        const unsigned char* X, const unsigned char* SX, float* y, int K, int N, int M, int ldy, int accum, float xScale) {
    extern __shared__ __align__(16) char sm[];
    const unsigned smb = (unsigned)__cvta_generic_to_shared(sm);
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3, l = lane & 7, m = lane >> 3, steps = K / 256;
    const int tiles = (M + 127) / 128, ti = blockIdx.x / tiles, tj = blockIdx.x % tiles, wa = (w & 3) * 32, wb = (w >> 2) * 32;
    // shared: [slice][256 lines][16 B], rows first. Steps of a line group follow one another.
    const uint4* p[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int k = t + i * 512, sl = k / NV_LINES, ln = k % NV_LINES; bool a = ln < 128; int x = ln & 127;
        p[i] = (const uint4*)((a ? W : X) + ((size_t)((a ? ti : tj) * 2 + x / NV_GL) * steps * 8 + sl) * NV_GL * 16) + x % NV_GL;
    }
    const uint4* z0;
    { int ln = t % NV_LINES; bool a = ln < 128; int x = ln & 127;
      z0 = (const uint4*)((a ? SW : SX) + (size_t)((a ? ti : tj) * 2 + x / NV_GL) * steps * NV_GL * 16) + x % NV_GL; }
    auto fill = [&](int s) {
        uint4 *d = (uint4*)(sm + (s & 1) * NV_BUF) + t, *e = (uint4*)(sm + 2 * NV_BUF + (s & 1) * NV_LINES * 16) + t;
        uint4 v[4], z;
        #pragma unroll
        for (int i = 0; i < 4; i++) v[i] = p[i][s * (8 * NV_GL)];
        if (t < NV_LINES) z = z0[s * NV_GL];
        #pragma unroll
        for (int i = 0; i < 4; i++) d[i * 512] = v[i];
        if (t < NV_LINES) *e = z;
    };
    float acc[2][4][4] = {};
    const unsigned oa = smb + (m >> 1) * NV_LINES * 16 + (wa + l + (m & 1) * 8) * 16;
    const unsigned ob = smb + (m & 1) * NV_LINES * 16 + (128 + wb + l + (m >> 1) * 8) * 16;
    fill(0);
    __syncthreads();
    for (int s = 0; s < steps; s++) {
        if (s + 1 < steps) fill(s + 1);
        const uint4* sc = (const uint4*)(sm + 2 * NV_BUF + (s & 1) * NV_LINES * 16) + q * 8 + g;
        uint4 ca = sc[wa], cb = sc[128 + wb];
        unsigned bo = (s & 1) * NV_BUF;
        #pragma unroll
        for (int C = 0; C < 4; C++) {
            unsigned a[2][4], b[2][4], at = bo + C * 2 * NV_LINES * 16;
            #pragma unroll
            for (int i = 0; i < 2; i++) { nv_ldm(a[i], oa + at + i * 256); nv_ldm(b[i], ob + at + i * 256); }
            unsigned xa = ((unsigned*)&ca)[C], xb = ((unsigned*)&cb)[C];
            nv_mma<0, 0>(acc[0][0], a[0], b[0], xa, xb); nv_mma<0, 1>(acc[0][1], a[0], b[0] + 2, xa, xb);
            nv_mma<0, 2>(acc[0][2], a[0], b[1], xa, xb); nv_mma<0, 3>(acc[0][3], a[0], b[1] + 2, xa, xb);
            nv_mma<1, 0>(acc[1][0], a[1], b[0], xa, xb); nv_mma<1, 1>(acc[1][1], a[1], b[0] + 2, xa, xb);
            nv_mma<1, 2>(acc[1][2], a[1], b[1], xa, xb); nv_mma<1, 3>(acc[1][3], a[1], b[1] + 2, xa, xb);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = ti * 128 + wa + (i >> 1) * 16 + g + 8 * (i & 1);
        if (r >= N) continue;
        float rs = rowScale[r] * xScale;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int tok = tj * 128 + wb + (j >> 1) * 8 + q * 2 + (j & 1);
            if (tok >= M) continue;
            float* o = y + (size_t)tok * ldy + r, v = acc[i >> 1][j >> 1][2 * (i & 1) + (j & 1)] * rs;
            *o = accum ? *o + v : v;
        }
    }
}

// 16 rows of W a block, a warp for a part of K. The four lanes of a quad take four slices of the
// same row; which value sits in which column of the tensor unit is free as long as both operands
// agree, so a lane keeps its 32 values as they lie in memory. e2m1 x ue4m3 x 2^-7 is exact in f16.
__device__ __forceinline__ void nv_words(unsigned* w, uint4 v) { w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w; }
// The products of a tile's sixteen rows with the activations at hand, for a slice of 32 values a lane.
template <int MT>
__device__ __forceinline__ void nv_tile(float (*to)[4], const unsigned (*pa)[4], const unsigned short* ps, const unsigned (*rx)[4][4]) {
    __half2 f[2][2];
    #pragma unroll
    for (int r = 0; r < 2; r++)
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            float v = __uint_as_float((unsigned)(ps[r] >> (8 * h) & 255) << 20) * 0x1p127f;
            f[r][h] = __float2half2_rn(v);
        }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned a[2][2];
        #pragma unroll
        for (int r = 0; r < 2; r++)
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                // two codes s ee m to f16 pairs of value x 2^-14: the exponent field takes ee, so 0.5 is a subnormal
                unsigned c = pa[r][j >> 1] >> (8 * (2 * (j & 1) + h)) & 255;
                unsigned u = ((c * 0x00200200u) & 0x0E000E00u) | ((c * 0x01001000u) & 0x80008000u);
                __half2 v; *(unsigned*)&v = u;
                v = __hmul2(v, f[r][j >> 2]);
                a[r][h] = *(unsigned*)&v;
            }
        #pragma unroll
        for (int t = 0; t < MT; t++) {
            float* d = to[t];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                         : "r"(a[0][0]), "r"(a[1][0]), "r"(a[0][1]), "r"(a[1][1]), "r"(rx[t][j >> 1][2 * (j & 1)]), "r"(rx[t][j >> 1][2 * (j & 1) + 1]));
        }
    }
}
// A block takes TW tiles of 16 rows: the activations are read again by every block, at 16 rows of them more
// than three times the bytes of one tile's weights.
template <int MT, int TW, int WARPS>
__device__ __forceinline__ void nv_few(const unsigned char* W, const unsigned char* SW, const float* rowScale, const __half* x, float* y,
                                       int K, int N, int M, int ldy, int accum) {
    __shared__ float part[WARPS][32][4 * MT * TW];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int g = lane >> 2, q = lane & 3, steps = K / 256, r0 = blockIdx.x * 16 * TW, in = r0 % NV_GL, end = 2 * ((warp + 1) * steps / warps);
    const size_t grp = (size_t)(r0 / NV_GL) * steps;
    struct Piece { unsigned a[2 * TW][4]; unsigned short s[2 * TW]; };
    struct Rows { unsigned x[MT][4][4]; };
    auto load = [&](Piece& p, int it) {
        int st = it >> 1, sl = (it & 1) * 4 + q;
        const unsigned char *c = W + ((grp + st) * 8 + sl) * NV_GL * 16 + (in + g) * 16, *z = SW + (grp + st) * NV_GL * 16 + (in + g) * 16 + sl * 2;
        #pragma unroll
        for (int i = 0; i < 2 * TW; i++) { nv_words(p.a[i], *(const uint4*)(c + i * 128)); p.s[i] = *(const unsigned short*)(z + i * 128); }
    };
    auto rows = [&](Rows& p, int it) {
        const int k = (it >> 1) * 256 + ((it & 1) * 4 + q) * 32;
        #pragma unroll
        for (int t = 0; t < MT; t++) {
            int tok = g + 8 * t;
            const uint4* s = (const uint4*)(x + (size_t)tok * K + k);
            #pragma unroll
            for (int i = 0; i < 4; i++) nv_words(p.x[t][i], tok < M ? s[i] : make_uint4(0, 0, 0, 0));
        }
    };
    float acc[TW][MT][4] = {};
    Piece cur, nxt;
    Rows xc, xn;
    int it = 2 * (warp * steps / warps);
    load(cur, it);
    if (MT == 1) rows(xc, it);
    for (; it < end; it++) {
        // the next piece is always set: with it left undefined after the last step, the compiler
        // dropped three quarters of a load
        if (it + 1 < end) load(nxt, it + 1); else nxt = cur;
        // two pieces of sixteen rows do not fit the registers: those are read for the piece at hand
        if (MT > 1) rows(xc, it); else if (it + 1 < end) rows(xn, it + 1); else xn = xc;
        #pragma unroll
        for (int tw = 0; tw < TW; tw++) nv_tile<MT>(acc[tw], cur.a + 2 * tw, cur.s + 2 * tw, xc.x);
        cur = nxt;
        if (MT == 1) xc = xn;
    }
    #pragma unroll
    for (int i = 0; i < 4 * MT * TW; i++) part[warp][lane][i] = acc[i / (4 * MT)][(i >> 2) % MT][i & 3];
    __syncthreads();
    // the first warps add the parts up, a tile each
    for (int tw = warp; tw < TW; tw += warps) {
        #pragma unroll
        for (int i = 0; i < 4 * MT; i++) {
            int tok = 8 * (i >> 2) + 2 * q + (i & 1), r = r0 + 16 * tw + g + 8 * ((i >> 1) & 1);
            if (tok >= M || r >= N) continue;
            float v = 0, *o = y + (size_t)tok * ldy + r;
            for (int s = 0; s < warps; s++) v += part[s][lane][4 * MT * tw + i];
            v *= rowScale[r] * 128.f;
            *o = accum ? *o + v : v;
        }
    }
}
#define NV_FEW(NAME, MT, TW, WARPS) \
extern "C" __global__ void __launch_bounds__(32 * WARPS, 1) NAME(const unsigned char* W, const unsigned char* SW, const float* rowScale, const __half* x, float* y, \
        int K, int N, int M, int ldy, int accum) { nv_few<MT, TW, WARPS>(W, SW, rowScale, x, y, K, N, M, ldy, accum); }
NV_FEW(nv4_few8, 1, 1, 17)
NV_FEW(nv4_few16, 2, 2, 17)
NV_FEW(nv4_few16_4, 2, 4, 8)
"#;
