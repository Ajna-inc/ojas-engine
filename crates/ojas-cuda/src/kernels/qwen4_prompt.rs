//! The hyper-connection reads and the ends of the gated delta-net mixer of the Qwen4 family for the
//! many rows of a prompt (`crate::qwen4::prompt`); `kernels::qwen4` has those of a step.
//!
//! A read is four launches. The streams are held as f32.
//!
//! | entry            | does                                                                       | launch |
//! |------------------|----------------------------------------------------------------------------|--------|
//! | `q4p_hc_read`    | the write of the block before, the norms, the injection; the normed streams in 16 bits | `[ceil(M / 2)]`, 256 |
//! | (`pq_gemm64pw_q80`) | the down product, a part a stream                                         | `[ceil(M / 64), 2, 4]`, 256 |
//! | `q4p_hc_low`     | the parts' sum and silu, in 16 bits                                         | `[ceil(M / 4)]`, 256 |
//! | `q4p_hc_up`      | the up product, the gates, the mean of the streams, its quantiser           | `[64, ceil(M / 64)]`, 128 |
//! | `q4p_gdn_ab`     | `gdn_ab` for either order of the two rows of gates                          | 1-D over M * hv |
//! | `q4p_gdn_conv`   | `gdn_conv` of one segment                                                   | `[ceil(channels / 128), ceil(M / 32)]`, 128 |
//! | `q4p_gdn_keep`   | `gdn_conv_keep` of one segment                                              | 1-D over channels |
//! | `q4p_gemm`       | `pq_gemm128tw_q80` in larger tiles, `y` by groups of 128 columns       | `[ceil(M / 128), ceil(N / 256)]`, 256 |
//! | `q4p_gdn_out`    | the norm and the sigmoid gate of the heads' answers, in 16 bits             | `[ceil(M * heads / 8)]`, 256 |
//!
//! Every product takes 16 bits of its activations (two planes, `pq_quant2`): this model does not bear 8. Over the 40 layers
//! an error of 1% in the first one's streams grows to tens of percent in a prompt's last row. The delta rule is `gdn_prep` and `gdn_run`,
//! whose products are of f32 accuracy, for the same reason.
//!
//! A token's bits do not depend on how many others there are or on its place among them.
use super::pq;

/// The parts of `pq` that these kernels use.
pub fn shared() -> String { pq::quantisers() }

/// Dynamic shared memory of `q4p_gemm`: four steps of 32 columns of 256 rows and 128 tokens in two planes, and two times the scales of eight.
pub const GEMM_BYTES: u32 = 4 * (256 + 2 * 128) * 32 + 2 * (256 * 16 + 128 * 32);

/// That of `q4p_hc_up`: the streams of 64 tokens, 32 values each.
pub const UP_BYTES: u32 = 4 * 64 * 4 * 32;   // the steps' 17,920 bytes are in it

/// The delta net's input product and its convolution.
pub const WIN: &str = r#"
// `gdn_conv` of one segment, `y` in the groups of `q4p_gemm`: a block 128 channels of 32 rows. Four taps and SiLU.
extern "C" __global__ void q4p_gdn_conv(const float* y, float* qkv, const float* cstate, const float* cw, const unsigned* seg, int n_ch) {
    const int M = (int)(seg[1] - seg[0]), i = threadIdx.x, c = blockIdx.x * 128 + i, t0 = blockIdx.y * 32;
    if (c >= n_ch) return;
    const float* taps = cstate + (long long)seg[2] * 3 * n_ch + c;
    const float* yg = y + (long long)blockIdx.x * M * 128 + i;
    const float4 w = ((const float4*)cw)[c];
    auto at = [&](int t) { return t < 0 ? taps[(long long)(t + 3) * n_ch] : yg[(long long)t * 128]; };
    float a = at(t0 - 3), b = at(t0 - 2), d = at(t0 - 1);
    for (int t = t0; t < min(t0 + 32, M); t++) {
        const float x = at(t), s = fmaf(w.z, d, fmaf(w.y, b, fmaf(w.x, a, w.w * x)));
        qkv[(long long)t * n_ch + c] = s / (1.0f + expf(-s));
        a = b; b = d; d = x;
    }
}

// `pq_gemm128tw_q80` with 128 tokens and 256 rows of W a block, the same sums in the same order, but `y` in groups
// of 128 columns, `[n / 128][m][n % 128]`: what follows reads a head's rows, which are then together. A warp has 32 x 128
// of them. Steps of 32 columns go round in shared memory: three on their way while one is multiplied.
struct HpRing { unsigned w[4][256][8], x[4][2][128][8]; unsigned short ws[2][256][8]; float xs[2][128][8]; };
__device__ __forceinline__ void hp_copy(void* to, const void* from, bool in) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"((unsigned)__cvta_generic_to_shared(to)), "l"(from), "r"(in ? 16 : 0));
}
extern "C" __global__ void __launch_bounds__(256, 1) q4p_gemm(const signed char* x, const signed char* xl, const float2* meta, const signed char* w, const unsigned short* hdr,
    float* y, int K, int N, int M) {
    extern __shared__ __align__(16) unsigned char hp_dynamic[];
    HpRing& s = *(HpRing*)hp_dynamic;
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, j2 = 2 * (lane & 3), nb = K / 32;
    const int wn = ((tid >> 5) & 1) * 128, wm = (tid >> 6) * 32, n0 = blockIdx.y * 256, m0 = blockIdx.x * 128;
    auto load = [&](int b) {
        if (b < nb) {
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                const int row = 128 * i + (tid >> 1), c = 4 * (tid & 1);
                hp_copy(&s.w[b & 3][row][c], w + (long long)(n0 + row) * K + 32 * b + 4 * c, n0 + row < N);
                if (row < 128)
                    #pragma unroll
                    for (int p = 0; p < 2; p++) hp_copy(&s.x[b & 3][p][row][c], (p ? xl : x) + (long long)(m0 + row) * K + 32 * b + 4 * c, m0 + row < M);
            }
            if ((b & 7) == 0) {
                const int h = (b >> 3) & 1;
                hp_copy(s.ws[h][tid], hdr + (long long)(n0 + tid) * nb + b, n0 + tid < N);
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    const int row = 128 * i + (tid >> 1), c = 4 * (tid & 1);
                    if (row < 128) hp_copy(&s.xs[h][row][c], pq_factors(meta, (long long)(m0 + row) * nb + b) + c, m0 + row < M);
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::);
    };
    float acc[8][4][4];
    #pragma unroll
    for (int i = 0; i < 128; i++) acc[i >> 4][(i >> 2) & 3][i & 3] = 0.f;
    load(0); load(1); load(2);
    #pragma unroll 1
    for (int b = 0; b < nb; b++) {
        asm volatile("cp.async.wait_group 2;" ::);
        __syncthreads();
        // every warp is past the step before, whose steps' memory this load takes: no barrier is wanted after the products
        load(b + 3);
        const int u = b & 3, h = (b >> 3) & 1, k = b & 7;
        unsigned a[8][4]; float e[8][2];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            hp_ld(a[i], s.w[u][wn + 16 * i + (lane & 15)] + (lane >> 4) * 4);
            #pragma unroll
            for (int c = 0; c < 2; c++) e[i][c] = hp_h2f(s.ws[h][wn + 16 * i + 8 * c + g][k]);
        }
        unsigned v[2][4];                                       // two times eight tokens
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                if ((t & 1) == 0) hp_ld(v[p], s.x[u][p][wm + 8 * t + (lane >> 4) * 8 + (lane & 7)] + ((lane >> 3) & 1) * 4);
                else { v[p][0] = v[p][2]; v[p][1] = v[p][3]; }
            }
            const float xs[2] = {s.xs[h][wm + 8 * t + j2][k], s.xs[h][wm + 8 * t + j2 + 1][k]};
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                float z[4];
                #pragma unroll
                for (int p = 0; p < 2; p++) {
                    int d[4];
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                        : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(v[p][0]), "r"(v[p][1]), "r"(p ? 0x4B400000 : 0x4B400000 - (3 << 14)));
                    #pragma unroll
                    for (int c = 0; c < 4; c++) z[c] = hp_plane(p, d[c], e[i][c >> 1], z[c]);
                }
                #pragma unroll
                for (int c = 0; c < 4; c++) acc[i][t][c] = fmaf(z[c], xs[c & 1], acc[i][t][c]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 128; i++) {
        const int c = i & 3, n = n0 + wn + 16 * (i >> 4) + 8 * (c >> 1) + g;
        const long long m = m0 + wm + 8 * ((i >> 2) & 3) + j2 + (c & 1);
        if (m < M && n < N) y[((long long)(n >> 7) * M + m) * 128 + (n & 127)] = acc[i >> 4][(i >> 2) & 3][c];
    }
}
"#;

pub const BODY: &str = r#"
#define HP_D 2048
#define HP_S 4
#define HP_K 8192
#define HP_RANK 256

__device__ __forceinline__ float hp_h2f(unsigned short h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float hp_byte(unsigned w, int k) { return __int_as_float(0x4B400000 + ((int)(w << (24 - 8 * k)) >> 24)) - 12582912.0f; }

// The sum `d` of plane p (hi, lo) of 32 products by a scale: its bits are the float 1.5 * 2^23 + the sum, less 3 * 2^14
// for hi, so that 256 of hi's and lo's leave the sum of the 16-bit values.
__device__ __forceinline__ float hp_plane(int p, int d, float e, float z) {
    return p ? fmaf(__int_as_float(d), e, z) : fmaf(__int_as_float(d), 256.f * e, -256.f * 12582912.f * e);
}

// A warp takes a stream of a token, 64 values a lane. `res_out` may be `res`.
// flags bit 0: there is a block output `blk` and the last read's injection `jp`; bit 1: rows of the
// down matrix past HP_RANK, the injection of the next write.
extern "C" __global__ void __launch_bounds__(256) q4p_hc_read(const float* res, const float* blk, const float* jp, float* res_out,
    const float* gamma, const signed char* nib, const unsigned char* hdr, float* inv_out, signed char* q8, signed char* ql, float2* meta, float* inj,
    unsigned M, unsigned flags, float eps) {
    __shared__ float part[2][HP_S][HP_S];                       // [token][row of the injection][stream]
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = warp & 3, two = warp >> 2;
    const long long m = 2ll * blockIdx.x + two;
    const bool in = m < M;
    float v[8][8], g[8][8];
    if (in) {
        const float4* rp = (const float4*)(res + (m * HP_S + c) * HP_D) + 2 * lane;
        const float4* gp = (const float4*)(gamma + c * HP_D) + 2 * lane;
        const float w = (flags & 1u) ? 2.0f / (1.0f + expf(-jp[m * HP_S + c] * 0.25f)) : 0.f;
        float4 r[8][2], b[8][2];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            r[i][0] = rp[64 * i]; r[i][1] = rp[64 * i + 1];
            const float4 g0 = gp[64 * i], g1 = gp[64 * i + 1];
            g[i][0] = g0.x; g[i][1] = g0.y; g[i][2] = g0.z; g[i][3] = g0.w; g[i][4] = g1.x; g[i][5] = g1.y; g[i][6] = g1.z; g[i][7] = g1.w;
        }
        if (flags & 1u) {
            const float4* bp = (const float4*)(blk + m * HP_D) + 2 * lane;
            #pragma unroll
            for (int i = 0; i < 8; i++) { b[i][0] = bp[64 * i]; b[i][1] = bp[64 * i + 1]; }
        }
        float4* to = (float4*)(res_out + (m * HP_S + c) * HP_D) + 2 * lane;
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            #pragma unroll
            for (int e = 0; e < 2; e++) { const float4 f = r[i][e]; v[i][4 * e] = f.x; v[i][4 * e + 1] = f.y; v[i][4 * e + 2] = f.z; v[i][4 * e + 3] = f.w; }
            if (flags & 1u) {
                const float a[8] = {b[i][0].x, b[i][0].y, b[i][0].z, b[i][0].w, b[i][1].x, b[i][1].y, b[i][1].z, b[i][1].w};
                #pragma unroll
                for (int e = 0; e < 8; e++) v[i][e] = fmaf(a[e], w, v[i][e]);
            }
            if ((flags & 1u) || res_out != res) {
                to[64 * i] = make_float4(v[i][0], v[i][1], v[i][2], v[i][3]);
                to[64 * i + 1] = make_float4(v[i][4], v[i][5], v[i][6], v[i][7]);
            }
            #pragma unroll
            for (int e = 0; e < 8; e++) ss = fmaf(v[i][e], v[i][e], ss);
        }
        const float inv = rsqrtf(warp_all_sum(ss) / (float)HP_D + eps);
        if (lane == 0) inv_out[m * HP_S + c] = inv;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            #pragma unroll
            for (int e = 0; e < 8; e++) v[i][e] = v[i][e] * inv * g[i][e];
        // eight values a lane, four lanes a 32-block
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float mx = 0.f;
            #pragma unroll
            for (int e = 0; e < 8; e++) mx = fmaxf(mx, fabsf(v[i][e]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float f = mx > 0.f ? 32512.f / mx : 0.f;
            unsigned o[2] = {0u, 0u}, l[2] = {0u, 0u};
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                const int q = __float2int_rn(v[i][e] * f), h = (q + 128) >> 8;
                o[e >> 2] |= ((unsigned)h & 255u) << (8 * (e & 3));
                l[e >> 2] |= ((unsigned)(q - (h << 8)) & 255u) << (8 * (e & 3));
            }
            ((uint2*)(ql + (m * HP_S + c) * HP_D))[32 * i + lane] = make_uint2(l[0], l[1]);
            ((uint2*)(q8 + (m * HP_S + c) * HP_D))[32 * i + lane] = make_uint2(o[0], o[1]);
            if ((lane & 3) == 0) *pq_factors(meta, (m * HP_S + c) * (HP_D / 32) + 8 * i + (lane >> 2)) = mx / 32512.f;
        }
    }
    if (!(flags & 2u)) return;
    #pragma unroll 1
    for (int j = 0; j < HP_S; j++) {
        float t = 0.f;
        if (in) {
            const long long row = HP_RANK + j;
            const uint2* wp = (const uint2*)(nib + row * HP_K + c * HP_D) + lane;
            const unsigned short* sp = (const unsigned short*)hdr + row * (HP_K / 32) + c * (HP_D / 32) + (lane >> 2);
            uint2 w[8]; unsigned short s[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) { w[i] = __ldg(wp + 32 * i); s[i] = __ldg(sp + 8 * i); }
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                float a = 0.f;
                #pragma unroll
                for (int e = 0; e < 8; e++) a = fmaf(hp_byte(e < 4 ? w[i].x : w[i].y, e & 3), v[i][e], a);
                t = fmaf(hp_h2f(s[i]), a, t);
            }
            t = warp_all_sum(t);
        }
        if (lane == 0) part[two][j][c] = t;
    }
    __syncthreads();
    if (threadIdx.x < 8) {
        const int a = threadIdx.x >> 2, j = threadIdx.x & 3;
        const float* p = part[a][j];
        if (2ll * blockIdx.x + a < M) inj[(2ll * blockIdx.x + a) * HP_S + j] = ((p[0] + p[1]) + p[2]) + p[3];
    }
}

// The low rank: `part[stream][M][HP_RANK]` summed, over 4, silu, in 16 bits.
extern "C" __global__ void q4p_hc_low(const float* part, signed char* q8, signed char* ql, float2* meta, unsigned M) {
    const unsigned q = blockIdx.x * 256u + threadIdx.x, m = q / (HP_RANK / 4);      // four values a lane
    const bool in = m < M;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (in) {
        float4 p[HP_S];
        #pragma unroll
        for (int c = 0; c < HP_S; c++) p[c] = ((const float4*)(part + (long long)c * M * HP_RANK))[q];
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const float z = (((((const float*)&p[0])[e] + ((const float*)&p[1])[e]) + ((const float*)&p[2])[e]) + ((const float*)&p[3])[e]) * 0.25f;
            v[e] = z / (1.0f + expf(-z));
        }
    }
    pq_store_quad<2>(v, in, q >> 3, q8, ql, meta);
}

__device__ __forceinline__ void hp_ld(unsigned* r, const unsigned* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}

// 64 tokens x 32 values of `mixed`: the 128 rows of the up matrix that gate them, row r being that of stream
// r & 3 and value r >> 2; the product as in `pq_gemmt`, a warp 16 tokens. Lane bits 0-1 are a pair of
// tokens, 2-3 the stream, 4 the value's lowest bit.
// flags: 2 `mixed` in 16 bits (as pq_quant2), 4 as f32.
extern "C" __global__ void __launch_bounds__(128, 2) q4p_hc_up(const float* res, const float* gamma, const float* inv, const signed char* lo8, const signed char* lol,
    const float2* lom, const signed char* nib, const unsigned char* hdr, float* mixed, signed char* qhi, signed char* qlo, float2* meta,
    unsigned M, unsigned flags) {
    // The steps' memory and, once they are done, the streams of the 64 tokens are the same bytes: a block takes 34 KB, so that two share an SM
    // (the card has 100 KB of shared memory an SM, 1 KB of it reserved by each block).
    extern __shared__ __align__(16) unsigned char hp_streams[];
    unsigned (*sW)[128][8] = (unsigned (*)[128][8])hp_streams;                       // 8192 bytes
    unsigned (*sX)[2][64][8] = (unsigned (*)[2][64][8])(hp_streams + 8192);          // 8192
    float (*sS)[128] = (float (*)[128])(hp_streams + 16384);                         // 1024
    float (*sT)[64] = (float (*)[64])(hp_streams + 17408);                           // 512
    float (*sR)[HP_S][32] = (float (*)[HP_S][32])hp_streams;                         // [64 tokens], after the steps
    __shared__ float sG[HP_S][32], sI[64][HP_S];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, j2 = 2 * (lane & 3);
    const int i0 = blockIdx.x * 32, wm = warp * 16;
    const long long m0 = 64ll * blockIdx.y, wrow = (long long)(tid & 3) * HP_D + i0 + (tid >> 2);
    uint4 w0, w1, x[2]; unsigned short ws; float xs;
    auto fetch = [&](int b) {
        w0 = __ldg((const uint4*)(nib + wrow * HP_RANK + 32 * b)); w1 = __ldg((const uint4*)(nib + wrow * HP_RANK + 32 * b) + 1);
        ws = __ldg((const unsigned short*)hdr + wrow * (HP_RANK / 32) + b);
        const long long m = m0 + (tid >> 1);
        #pragma unroll
        for (int p = 0; p < 2; p++) x[p] = m < M ? *(const uint4*)((p ? lol : lo8) + m * HP_RANK + 32 * b + 16 * (tid & 1)) : make_uint4(0u, 0u, 0u, 0u);
        xs = tid < 64 && m0 + tid < M ? *pq_factors(lom, (m0 + tid) * (HP_RANK / 32) + b) : 0.f;
    };
    float acc[8][2][4];
    #pragma unroll
    for (int i = 0; i < 64; i++) acc[i >> 3][(i >> 2) & 1][i & 3] = 0.f;
    fetch(0);
    #pragma unroll 1
    for (int b = 0; b < HP_RANK / 32; b++) {
        const int u = b & 1;
        ((uint4*)sW[u][tid])[0] = w0; ((uint4*)sW[u][tid])[1] = w1;
        sS[u][tid] = hp_h2f(ws);
        #pragma unroll
        for (int p = 0; p < 2; p++) *(uint4*)&sX[u][p][tid >> 1][4 * (tid & 1)] = x[p];
        if (tid < 64) sT[u][tid] = xs;
        if (b + 1 < HP_RANK / 32) fetch(b + 1);
        else {
            sG[tid & 3][tid >> 2] = gamma[(tid & 3) * HP_D + i0 + (tid >> 2)];
            const long long m = m0 + (tid >> 1);
            *(float2*)&sI[tid >> 1][2 * (tid & 1)] = m < M ? ((const float2*)(inv + m * HP_S))[tid & 1] : make_float2(0.f, 0.f);
        }
        __syncthreads();
        unsigned t4[2][4];
        #pragma unroll
        for (int p = 0; p < 2; p++) hp_ld(t4[p], sX[u][p][wm + (lane >> 4) * 8 + (lane & 7)] + ((lane >> 3) & 1) * 4);
        const float s4[2][2] = {{sT[u][wm + j2], sT[u][wm + j2 + 1]}, {sT[u][wm + 8 + j2], sT[u][wm + 8 + j2 + 1]}};
        #pragma unroll
        for (int n = 0; n < 8; n++) {
            unsigned a[4];
            hp_ld(a, sW[u][16 * n + (lane & 15)] + (lane >> 4) * 4);
            const float e[2] = {sS[u][16 * n + g], sS[u][16 * n + 8 + g]};
            #pragma unroll
            for (int t = 0; t < 2; t++) {
                float z[4];
                #pragma unroll
                for (int p = 0; p < 2; p++) {
                    int d[4];
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(t4[p][2 * t]), "r"(t4[p][2 * t + 1]), "r"(p ? 0x4B400000 : 0x4B400000 - (3 << 14)));
                    #pragma unroll
                    for (int c = 0; c < 4; c++) z[c] = hp_plane(p, d[c], e[c >> 1], z[c]);
                }
                #pragma unroll
                for (int c = 0; c < 4; c++) acc[n][t][c] = fmaf(z[c], s4[t][c & 1], acc[n][t][c]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 16; i++) {                              // what the end needs
        const int it = tid + 128 * i, t = it >> 5, c = (it >> 3) & 3;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"((unsigned)__cvta_generic_to_shared(&sR[t][c][4 * (it & 7)])),
            "l"(res + ((m0 + t) * HP_S + c) * HP_D + i0 + 4 * (it & 7)), "r"(m0 + t < M ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::);
    __syncthreads();
    // a lane's four tokens: 16 gated values of its stream, then their sums over the streams, four a token
    const int c = g & 3, odd = g >> 2;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const int t = k >> 1, to = wm + 8 * t + j2 + (k & 1);
        const float iv = sI[to][c];
        float y[16];
        #pragma unroll
        for (int n = 0; n < 16; n++) {                          // value 2 n + odd
            const int i = 2 * n + odd;
            y[n] = (sR[to][c][i] * iv * sG[c][i]) * (1.0f / (1.0f + expf(-acc[n >> 1][t][2 * (n & 1) + (k & 1)])));
        }
        #pragma unroll
        for (int n = 0; n < 8; n++) {
            const bool up = c & 2;
            y[n] = (up ? y[8 + n] : y[n]) + __shfl_xor_sync(0xffffffffu, up ? y[n] : y[8 + n], 8);
        }
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            const bool up = c & 1;
            y[n] = 0.25f * ((up ? y[4 + n] : y[n]) + __shfl_xor_sync(0xffffffffu, up ? y[n] : y[4 + n], 4));
        }
        // values 8 c + 2 n + odd: with the lane of the other parity, four neighbours each
        float v[4];
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            const float o = __shfl_xor_sync(0xffffffffu, odd ? y[n] : y[2 + n], 16), own = odd ? y[2 + n] : y[n];
            v[2 * n] = odd ? o : own; v[2 * n + 1] = odd ? own : o;
        }
        const long long m = m0 + to, b = m * (HP_D / 32) + blockIdx.x;
        const int at = 2 * c + odd;
        const bool in = m < M;
        if (in && (flags & 4u)) ((float4*)(mixed + m * HP_D + i0))[at] = make_float4(v[0], v[1], v[2], v[3]);
        if (!(flags & 2u)) continue;
        float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        #pragma unroll
        for (int o = 4; o < 32; o += o) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float f = mx > 0.f ? 32512.f / mx : 0.f, s = mx / 32512.f;
        unsigned oh = 0u, ol = 0u; int sum = 0;
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const int q = __float2int_rn(v[e] * f), h = (q + 128) >> 8;
            sum += q;
            oh |= ((unsigned)h & 255u) << (8 * e);
            ol |= ((unsigned)(q - (h << 8)) & 255u) << (8 * e);
        }
        #pragma unroll
        for (int o = 4; o < 32; o += o) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (!in) continue;
        ((unsigned*)(qhi + b * 32))[at] = oh;
        ((unsigned*)(qlo + b * 32))[at] = ol;
        if (at == 0) pq_put_factors(meta, b, s, s * (float)sum);
    }
}

// `emb` as the four streams of its rows.
extern "C" __global__ void q4p_hc_init(const float* emb, float* res, unsigned M) {
    const unsigned q = blockIdx.x * blockDim.x + threadIdx.x, m = q / (HP_D / 8), i = q % (HP_D / 8);
    if (m >= M) return;
    const float4 a = ((const float4*)(emb + (long long)m * HP_D))[2 * i], b = ((const float4*)(emb + (long long)m * HP_D))[2 * i + 1];
    #pragma unroll
    for (int c = 0; c < HP_S; c++) { float4* p = (float4*)(res + ((long long)m * HP_S + c) * HP_D) + 2 * i; p[0] = a; p[1] = b; }
}

// `gdn_ab` with the gates' rows at `src` + 0 and `src` + hv: beta's first if `beta_first`.
extern "C" __global__ void q4p_gdn_ab(const float* src, float* alpha, float* beta, const float* dt, const float* a,
    int hv, int M, int lds, int beta_first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * hv) return;
    const int w = i % hv;
    const float* p = src + (long long)(i / hv) * lds + w;
    const float x = p[beta_first ? hv : 0] + dt[w], sp = x > 20.0f ? x : logf(1.0f + expf(x));
    alpha[i] = sp * a[w];
    beta[i] = 1.0f / (1.0f + expf(-p[beta_first ? 0 : hv]));
}

// `gdn_conv_keep` of one segment, `y` in the groups of `q4p_gemm`
extern "C" __global__ void q4p_gdn_keep(const float* y, float* cstate, const unsigned* seg, int n_ch) {
    const int M = (int)(seg[1] - seg[0]), c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_ch) return;
    cstate += (long long)seg[2] * 3 * n_ch + c;
    for (int j = 0; j < 3; j++) {                     // ascending: reads are never behind the writes
        const int t = M - 3 + j;
        cstate[(long long)j * n_ch] = t < 0 ? cstate[(long long)(t + 3) * n_ch] : y[((long long)(c >> 7) * M + t) * 128 + (c & 127)];
    }
}

// A head of 128 answers a warp: unit mean square, the gains `w`, the sigmoid of the gate `z[head][m]`; 16 bits.
extern "C" __global__ void q4p_gdn_out(const float* x, const float* w, const float* z, signed char* q8, signed char* ql, float2* meta,
    int heads, float eps, int M) {
    const int lane = threadIdx.x & 31, unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), m = unit / heads, h = unit % heads;
    if (m >= M) return;
    const long long at = ((long long)m * heads + h) * 32 + lane;        // float4s
    const float4 a = ((const float4*)x)[at], g = ((const float4*)w)[lane], b = ((const float4*)(z + ((long long)h * M + m) * 128))[lane];
    const float inv = rsqrtf(warp_all_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w) / 128.0f + eps);
    const float v[4] = {a.x * inv * g.x * (1.0f / (1.0f + expf(-b.x))), a.y * inv * g.y * (1.0f / (1.0f + expf(-b.y))),
                        a.z * inv * g.z * (1.0f / (1.0f + expf(-b.z))), a.w * inv * g.w * (1.0f / (1.0f + expf(-b.w)))};
    pq_store_quad<2>(v, true, at >> 3, q8, ql, meta);
}
// `y[m][n] = sum over k of x[m][k] * w[n][k]`: f32 rows against bf16 weights, 64 rows by 64 outputs a block (a thread 4 by 4), the sums in f32 in the
// order of k. For products that sit between the kernels of sixteen rows (the attention's indexer, the n-gram layer's projections).
extern "C" __global__ void __launch_bounds__(256) q4p_xw_bf16(const float* __restrict__ x, const unsigned short* __restrict__ w, float* y, int K, int N, int M) {
    __shared__ __align__(16) float xs[32][68], ws[32][68];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int m0 = blockIdx.x * 64, n0 = blockIdx.y * 64;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 16; i++) acc[i >> 2][i & 3] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + 256 * i, r = idx >> 3, c4 = idx & 7, m = m0 + r;
            const float4 v = m < M ? __ldg((const float4*)(x + (long long)m * K + k0) + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
            xs[4 * c4][r] = v.x; xs[4 * c4 + 1][r] = v.y; xs[4 * c4 + 2][r] = v.z; xs[4 * c4 + 3][r] = v.w;
        }
        {
            const int r = tid >> 2, c8 = tid & 3, n = n0 + r;
            const uint4 q = n < N ? __ldg((const uint4*)(w + (long long)n * K + k0) + c8) : make_uint4(0u, 0u, 0u, 0u);
            const unsigned u[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                ws[8 * c8 + 2 * j][r] = __uint_as_float(u[j] << 16);
                ws[8 * c8 + 2 * j + 1][r] = __uint_as_float(u[j] & 0xffff0000u);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk++) {
            const float4 a = *(const float4*)&xs[kk][4 * tx], b = *(const float4*)&ws[kk][4 * ty];
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int m = m0 + 4 * tx + i;
        if (m < M && n0 + 4 * ty + 3 < N) *(float4*)(y + (long long)m * N + n0 + 4 * ty) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}
"#;

pub const NAMES: &[&str] = &["q4p_hc_read", "q4p_hc_low", "q4p_hc_up", "q4p_hc_init", "q4p_gdn_ab", "q4p_gdn_out", "q4p_gdn_conv", "q4p_gdn_keep", "q4p_gemm", "q4p_xw_bf16"];
