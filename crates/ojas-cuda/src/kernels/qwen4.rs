//! The hyper-connection mixers of the Qwen4 family (`crate::qwen4`): four streams of 2048 values per
//! row, two reads a layer.
//!
//! A read takes the streams `R` of the layer before and what the block after them made (`B`, with the
//! injection `j` that the last read gave), forms `R' = R + B * 2 sigmoid(j / 4)` in every stream (the
//! write), normalises each stream to unit mean square times a gain, makes `lo = silu(down . xn / 4)`
//! (256) and the injection of the next write `down' . xn` (4), and
//! `mixed = mean over streams (xn * sigmoid(up . lo))`. `mixed` is what the block takes, as f32 and as
//! the 16-bit block fixed point of `pq_quant2` for the products that follow.
//!
//! | entry         | does                                                                 | launch |
//! |---------------|----------------------------------------------------------------------|--------|
//! | `q4_hc_down_<R>` | the write, the norms, the down products of each stream; `R'` out     | `[ceil(n / 8), 4, ceil(M / R)]`, 256 |
//! | `q4_hc_up_<R>`   | the sums of the streams (`lo`, injection), the up products, the gate, the mean; the quantiser | `[64, ceil(M / R)]`, 512 |
//! | `q4_hc_init`  | the four streams of a row start as its embedding                        | 1-D over M * 512 |
//!
//! Weights are the planes of `crate::pq` (Q8_0). A row's bits do not depend on the other rows: a block is
//! one row's, and every sum is in an order that nothing else sets.
use super::pq;

/// The parts of `pq` that these kernels use.
pub fn shared() -> String {
    let at = pq::BODY.find("// The two factors of block b").expect("a part of `pq`");
    let to = pq::BODY.find("// ---- activation quantisers").expect("its end");
    pq::BODY[at..to].to_string()
}

pub const BODY: &str = r#"
#define HC_D 2048
#define HC_S 4
#define HC_K 8192
#define HC_RANK 256

__device__ __forceinline__ float hc_h2f(unsigned short h) { return __half2float(__ushort_as_half(h)); }
// byte k of w as a signed value in a float, with full-rate adds: the float 1.5 * 2^23 + q has q in its low bits
__device__ __forceinline__ float hc_b(unsigned w, int k) {
    return __int_as_float(0x4B400000 + ((int)(w << (24 - 8 * k)) >> 24)) - 12582912.0f;
}
__device__ __forceinline__ float hc_silu(float z) { return z / (1.0f + expf(-z)); }

// 16 int8 of a weight row against 16 values (chunk cc of the row, the values four to a float4 in `x`, which are
// stored with their position's low bits turned by the chunk's: the lanes of a warp read their chunks'
// float4s from other banks): the block's own sum, added in order.
__device__ __forceinline__ float hc_dot16(const uint4 q, const float4* x, int cc) {
    const unsigned w[4] = {q.x, q.y, q.z, q.w};
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const float4 a = x[(4 * cc + i) ^ (cc & 7)];
        s = fmaf(hc_b(w[i], 0), a.x, s);
        s = fmaf(hc_b(w[i], 1), a.y, s);
        s = fmaf(hc_b(w[i], 2), a.z, s);
        s = fmaf(hc_b(w[i], 3), a.w, s);
    }
    return s;
}

// One stream (blockIdx.y) of RR rows (from RR blockIdx.z) against eight rows of the down matrix (a warp each,
// group blockIdx.x): the write and the norm of the stream, which is a quarter of K, and the products of its
// 2048 values, left in `pz` for `q4_hc_up`, which adds the four streams' sums. A row has the same bits
// with any RR: the weights are read once for the rows of a block, each is summed on its own.
// flags bit 0: there is a block output `blk` and the last read's injection `jp` to write; res_out may not
// be res. `n`: rows of the down matrix, the first HC_RANK the low-rank ones. `m`: rows in all.
template <int RR>
__device__ __forceinline__ void hc_down_body(const float* res, const float* blk, const float* jp, float* res_out,
    const float* gamma, const signed char* nib, const unsigned char* hdr, float* inv_out, float* pz,
    unsigned n, unsigned flags, float eps, unsigned m) {
    __shared__ __align__(16) float xs[RR][HC_D];
    __shared__ float red[RR][8];
    const int g = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = g * 8 + warp, row0 = blockIdx.z * RR;
    // everything this block reads, at once
    uint4 wq[4]; unsigned short ws[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int cc = i * 32 + lane;
        if (wr < (int)n) {
            wq[i] = __ldg((const uint4*)(nib + (long long)wr * HC_K + c * HC_D) + cc);
            ws[i] = __ldg((const unsigned short*)hdr + (long long)wr * (HC_K / 32) + c * (HC_D / 32) + (cc >> 1));
        } else { wq[i] = make_uint4(0, 0, 0, 0); ws[i] = 0; }
    }
    const float4* gp = (const float4*)(gamma + c * HC_D);
    float4 ga[2], a[RR][2], b[RR][2];
    #pragma unroll
    for (int j = 0; j < 2; j++) ga[j] = gp[tid + 256 * j];
    float ss[RR], w[RR];
    #pragma unroll
    for (int r = 0; r < RR; r++) {
        const long long row = row0 + r;
        w[r] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            a[r][j] = make_float4(0.f, 0.f, 0.f, 0.f); b[r][j] = a[r][j];
            if (row < m) a[r][j] = ((const float4*)(res + (row * HC_S + c) * HC_D))[tid + 256 * j];
        }
        if ((flags & 1u) && row < m) {
            #pragma unroll
            for (int j = 0; j < 2; j++) b[r][j] = ((const float4*)(blk + row * HC_D))[tid + 256 * j];
            w[r] = 2.0f / (1.0f + expf(-jp[row * HC_S + c] * 0.25f));
        }
    }
    #pragma unroll
    for (int r = 0; r < RR; r++) {
        const long long row = row0 + r;
        ss[r] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            if (flags & 1u) { a[r][j].x = a[r][j].x + b[r][j].x * w[r]; a[r][j].y = a[r][j].y + b[r][j].y * w[r]; a[r][j].z = a[r][j].z + b[r][j].z * w[r]; a[r][j].w = a[r][j].w + b[r][j].w * w[r]; }
            const int q = tid + 256 * j;
            if (row < m && q % (int)gridDim.x == g) ((float4*)(res_out + (row * HC_S + c) * HC_D))[q] = a[r][j];
            ss[r] += a[r][j].x * a[r][j].x + a[r][j].y * a[r][j].y + a[r][j].z * a[r][j].z + a[r][j].w * a[r][j].w;
        }
        ss[r] = warp_all_sum(ss[r]);
        if (lane == 0) red[r][warp] = ss[r];
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < RR; r++) {
        float t = red[r][0];
        #pragma unroll
        for (int i = 1; i < 8; i++) t += red[r][i];
        const float inv = rsqrtf(t / (float)HC_D + eps);
        if (g == 0 && tid == 0 && row0 + r < (int)m) inv_out[(row0 + r) * HC_S + c] = inv;
        #pragma unroll
        for (int j = 0; j < 2; j++)
            ((float4*)xs[r])[(tid + 256 * j) ^ (((tid + 256 * j) >> 2) & 7)] = make_float4(a[r][j].x * inv * ga[j].x, a[r][j].y * inv * ga[j].y, a[r][j].z * inv * ga[j].z, a[r][j].w * inv * ga[j].w);
    }
    __syncthreads();
    float acc[RR];
    #pragma unroll
    for (int r = 0; r < RR; r++) acc[r] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const float d = hc_h2f(ws[i]);
        #pragma unroll
        for (int r = 0; r < RR; r++) acc[r] += d * hc_dot16(wq[i], (const float4*)xs[r], i * 32 + lane);
    }
    #pragma unroll
    for (int r = 0; r < RR; r++) {
        const float t = warp_all_sum(acc[r]);
        if (lane == 0 && wr < (int)n && row0 + r < (int)m) pz[((long long)(row0 + r) * 264 + wr) * HC_S + c] = t;
    }
}
#define HC_DOWN(RR) extern "C" __global__ void __launch_bounds__(256) q4_hc_down_##RR(const float* res, const float* blk, const float* jp, \
    float* res_out, const float* gamma, const signed char* nib, const unsigned char* hdr, float* inv_out, float* pz, \
    unsigned n, unsigned flags, float eps, unsigned m) { hc_down_body<RR>(res, blk, jp, res_out, gamma, nib, hdr, inv_out, pz, n, flags, eps, m); }
HC_DOWN(1) HC_DOWN(2) HC_DOWN(4)

// RR rows (from RR blockIdx.y), 32 values of `mixed` a block (blockIdx.x): the sums of the four streams'
// blocks of the down products (the low rank, and from block 0 the injection), then the 128 rows of the up
// matrix of the four streams that go with those values, a warp eight, a row of K = 256 across the lanes. A
// warp of the first RR finishes a row. flags bit 0: write the quantised row too.
template <int RR>
__device__ __forceinline__ void hc_up_body(const float* res, const float* gamma, const float* pz, const float* inv,
    const signed char* nib, const unsigned char* hdr, float* mixed, signed char* qhi, signed char* qlo, float2* meta, float* inj,
    const char* pf, unsigned n, unsigned flags, unsigned m, unsigned pf_lines) {
    __shared__ __align__(16) float los[RR][HC_RANK];
    __shared__ float gs[RR][128];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, i0 = blockIdx.x * 32, row0 = blockIdx.y * RR;
    uint2 wq[8]; unsigned short ws[8];
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        const int rr = warp * 8 + u, ur = (rr >> 5) * HC_D + i0 + (rr & 31);
        wq[u] = __ldg((const uint2*)(nib + (long long)ur * HC_RANK) + lane);
        ws[u] = __ldg((const unsigned short*)hdr + (long long)ur * (HC_RANK / 32) + (lane >> 2));
    }
    // what the warp that finishes row `warp` ends with
    float xr[HC_S], gm[HC_S], iv[HC_S];
    const bool fin = warp < RR && row0 + warp < (int)m;
    if (fin) {
        #pragma unroll
        for (int c = 0; c < HC_S; c++) {
            xr[c] = res[(((long long)row0 + warp) * HC_S + c) * HC_D + i0 + lane];
            gm[c] = gamma[c * HC_D + i0 + lane];
            iv[c] = inv[(row0 + warp) * HC_S + c];
        }
    }
    // the low rank: the sums of the four streams' blocks, in the order of the streams
    #pragma unroll
    for (int r = 0; r < RR; r++) {
        const int row = row0 + r;
        if (row < (int)m && tid < HC_RANK) {
            const float4 p = *(const float4*)(pz + ((long long)row * 264 + tid) * HC_S);
            los[r][tid] = hc_silu((((p.x + p.y) + p.z) + p.w) * 0.25f);
        } else if (row < (int)m && blockIdx.x == 0 && tid < HC_RANK + HC_S && tid < (int)n && tid >= HC_RANK) {
            const float4 p = *(const float4*)(pz + ((long long)row * 264 + tid) * HC_S);
            inj[row * HC_S + (tid - HC_RANK)] = ((p.x + p.y) + p.z) + p.w;
        }
    }
    // The first `pf_lines` lines of 128 bytes of the weights of the launch that follows go to the L2: a read keeps the memory's rate mostly idle, and
    // that launch finds what it reads first there. (A hint: it changes no value.)
    if (blockIdx.y == 0)
        for (unsigned li = blockIdx.x * blockDim.x + tid; li < pf_lines; li += gridDim.x * blockDim.x) asm volatile("prefetch.global.L2 [%0];" :: "l"(pf + 128ull * li));
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < RR; r++) {
        const float4 l0 = *(const float4*)(los[r] + 8 * lane), l1 = *(const float4*)(los[r] + 8 * lane + 4);
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            const unsigned a = wq[u].x, b = wq[u].y;
            float s = hc_b(a, 0) * l0.x;
            s = fmaf(hc_b(a, 1), l0.y, s);
            s = fmaf(hc_b(a, 2), l0.z, s);
            s = fmaf(hc_b(a, 3), l0.w, s);
            s = fmaf(hc_b(b, 0), l1.x, s);
            s = fmaf(hc_b(b, 1), l1.y, s);
            s = fmaf(hc_b(b, 2), l1.z, s);
            s = fmaf(hc_b(b, 3), l1.w, s);
            const float g = warp_all_sum(hc_h2f(ws[u]) * s);
            if (lane == 0) gs[r][warp * 8 + u] = g;
        }
    }
    __syncthreads();
    if (!fin) return;
    const int row = row0 + warp;
    float out = 0.0f;
    #pragma unroll
    for (int c = 0; c < HC_S; c++) out += (xr[c] * iv[c] * gm[c]) * (1.0f / (1.0f + expf(-gs[warp][c * 32 + lane])));
    out *= 0.25f;
    mixed[(long long)row * HC_D + i0 + lane] = out;
    if (!(flags & 1u)) return;
    // the 32 values of this block, quantised as pq_quant2 does
    float mx = fabsf(out);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float f = mx > 0.f ? 32512.f / mx : 0.f, s = mx / 32512.f;
    const int q = __float2int_rn(out * f), h = (q + 128) >> 8;
    int sum = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const long long b = (long long)row * (HC_D / 32) + blockIdx.x;
    qhi[b * 32 + lane] = (signed char)h;
    qlo[b * 32 + lane] = (signed char)(q - (h << 8));
    if (lane == 0) pq_put_factors(meta, b, s, s * (float)sum);
}
#define HC_UP(RR) extern "C" __global__ void __launch_bounds__(512) q4_hc_up_##RR(const float* res, const float* gamma, const float* pz, \
    const float* inv, const signed char* nib, const unsigned char* hdr, float* mixed, signed char* qhi, signed char* qlo, float2* meta, \
    float* inj, const char* pf, unsigned n, unsigned flags, unsigned m, unsigned pf_lines) { hc_up_body<RR>(res, gamma, pz, inv, nib, hdr, mixed, qhi, qlo, meta, inj, pf, n, flags, m, pf_lines); }
HC_UP(1) HC_UP(2) HC_UP(4)

extern "C" __global__ void q4_hc_init(const float* emb, float* res, unsigned m) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;       // float4 of a row's four streams
    if (i >= m * 512u * HC_S) return;
    const unsigned r = i / (512u * HC_S), k = i % 512u;
    ((float4*)res)[i] = ((const float4*)emb)[r * 512u + k];
}

// ---- sparse attention with the indexer (`crate::qwen4::QsaLayer`) -----------------------------------------
//
// A row of a step is at position pos = ctl[0] + row. 16 query heads of 256 and 2 key/value heads of 256 (the 8 heads of
// a key/value head are the M side of the MMAs); an indexer of 4 heads of 128 over pooled keys, one per 4 cache cells.
// Row `r` sees the complete blocks (pos + 1) / 4 and the open tail (pos + 1) % 4 cells; of the blocks it takes the 512 whose score
// (sum over the 4 indexer heads of relu(q . k) / sqrt(128)) is highest, ties to the lowest index, all of them where
// there are no more. A row's bits do not depend on the other rows of the step: every sum is in an order that nothing
// else sets.
//
// | entry          | does                                                                   | launch |
// |----------------|------------------------------------------------------------------------|--------|
// | `q4a_idx`      | the indexer's projections (bf16 weights, f32 rows): 512 of q, 128 of k | `[160]`, 128 |
// | `q4a_prep`     | norms and rope of q, k and the indexer's q; k, v and the raw indexer key into the caches | `[4, M]`, 256 |
// | `q4a_score`    | the pooled keys of the blocks this step completed or changed, the block scores of every row | `[cap / 32]`, 256 |
// | `q4a_select`   | the 512 blocks of each row, ascending                                   | `[M]`, 1024 |
// | `q4a_attn`     | attention over 32 selected cells (spans) for each key/value head, MMAs | `[65, 2, M]`, 128 |
// | `q4a_merge`    | the spans together, the sigmoid gate, the 16-bit quantiser of the output projection | `[128, M]`, 256 |
#define QA_HQ 16
#define QA_HKV 2
#define QA_D 256
#define QA_IH 4
#define QA_ID 128
#define QA_SEL 512
#define QA_YW 9216
#define QA_IW 640
#define QA_SPAN 32
#define QA_NSPAN 65
#define QA_SUP 128
#define QA_NSUP 17
#define QA_KS 264

// cos and sin of the rope of the 32 pairs of a row at position `pos` (the first 64 dims of a head, base 1e7): the angle
// in f64 and brought below 2 pi there, the sine and cosine of what is left in f32
__device__ const double qa_freq[32] = {1, 0.60429639023813286, 0.36517412725483772, 0.22067340690845899, 0.1333521432163324, 0.080584218776148187, 0.048696752516586311, 0.029427271762092817, 0.017782794100389229, 0.010746078283213174, 0.006493816315762113, 0.0039241897584845363, 0.0023713737056616554, 0.0014330125702369627, 0.00086596432336006539, 0.00052329911468149473, 0.00031622776601683794, 0.00019109529749704405, 0.00011547819846894582, 6.9783058485986635e-05, 4.2169650342858222e-05, 2.5482967479793464e-05, 1.5399265260594919e-05, 9.3057204092969904e-06, 5.6234132519034912e-06, 3.3982083289425593e-06, 2.0535250264571461e-06, 1.2409377607517195e-06, 7.4989420933245585e-07, 4.5315836376008179e-07, 2.7384196342643614e-07, 1.6548170999431814e-07};
__device__ __forceinline__ void qa_rope_table(float2* cs, unsigned pos) {
    if (threadIdx.x < 32) {
        const double a = (double)pos * qa_freq[threadIdx.x];
        const float r = (float)(a - 6.283185307179586 * rint(a * 0.15915494309189535));
        float s, c;
        sincosf(r, &s, &c);
        cs[threadIdx.x] = make_float2(c, s);
    }
}

// R rows (from r0) of x against the row's weights `wq`: the same sums for any R
template <int R>
__device__ __forceinline__ void qa_idx_rows(const float* __restrict__ x, const uint4* wq, float* y, int row, int r0, int m, int lane) {
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const int c = j * 32 + lane;
        const unsigned u[4] = {wq[j].x, wq[j].y, wq[j].z, wq[j].w};
        float wv[8];
        #pragma unroll
        for (int i = 0; i < 4; i++) { wv[2 * i] = __uint_as_float(u[i] << 16); wv[2 * i + 1] = __uint_as_float(u[i] & 0xFFFF0000u); }
        #pragma unroll
        for (int r = 0; r < R; r++) {
            const float4 a = ((const float4*)(x + (long long)min(r0 + r, m - 1) * 2048))[2 * c], b = ((const float4*)(x + (long long)min(r0 + r, m - 1) * 2048))[2 * c + 1];
            float s = acc[r];
            s = fmaf(wv[0], a.x, s); s = fmaf(wv[1], a.y, s); s = fmaf(wv[2], a.z, s); s = fmaf(wv[3], a.w, s);
            s = fmaf(wv[4], b.x, s); s = fmaf(wv[5], b.y, s); s = fmaf(wv[6], b.z, s); s = fmaf(wv[7], b.w, s);
            acc[r] = s;
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        const float t = warp_all_sum(acc[r]);
        if (lane == 0 && r0 + r < m) y[(r0 + r) * QA_IW + row] = t;
    }
}

extern "C" __global__ void __launch_bounds__(128) q4a_idx(const float* __restrict__ x, const unsigned short* __restrict__ w, float* y, unsigned m) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 4 + warp;
    // the row's 4 KB of weights, in flight at once
    uint4 wq[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) wq[j] = __ldg((const uint4*)(w + (long long)row * 2048) + j * 32 + lane);
    if (m == 1) { qa_idx_rows<1>(x, wq, y, row, 0, 1, lane); return; }
    for (int r0 = 0; r0 < (int)m; r0 += 4) qa_idx_rows<4>(x, wq, y, row, r0, m, lane);
}

extern "C" __global__ void __launch_bounds__(256) q4a_prep(const float* y, const float* iy, const float* qn, const float* kn, const float* iqn,
    __half* qh, __half* kc, __half* vc, float* iqs, float* rawk, const unsigned* ctl, unsigned cap, unsigned eps_bits) {
    __shared__ float2 cs[32];
    __shared__ float xs[8][256];
    const int row = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned pos = ctl[0] + row;
    qa_rope_table(cs, pos);
    __syncthreads();
    const int job = blockIdx.x * 8 + warp;
    if (job >= 25) return;
    const float eps = __uint_as_float(eps_bits);
    // what the job reads, its width, its norm gain, whether it turns (rope)
    const float* src; const float* gain = 0; int n = 256; bool rot = true;
    if (job < 16) { src = y + (long long)row * QA_YW + job * 512; gain = qn; }
    else if (job < 18) { src = y + (long long)row * QA_YW + 8192 + (job - 16) * 256; gain = kn; }
    else if (job < 20) { src = y + (long long)row * QA_YW + 8704 + (job - 18) * 256; rot = false; }
    else if (job < 24) { src = iy + row * QA_IW + (job - 20) * 128; gain = iqn; n = 128; }
    else { src = iy + row * QA_IW + 512; n = 128; rot = false; }
    float* x = xs[warp];
    float ss = 0.0f;
    for (int e = lane; e < n; e += 32) { const float v = src[e]; x[e] = v; ss += v * v; }
    if (gain) {
        ss = warp_all_sum(ss);
        const float inv = 1.0f / sqrtf(ss / (float)n + eps);
        for (int e = lane; e < n; e += 32) x[e] = x[e] * inv * gain[e];
    }
    __syncwarp();
    if (rot) {
        const float x0 = x[lane], x1 = x[lane + 32], c = cs[lane].x, s = cs[lane].y;
        __syncwarp();
        x[lane] = x0 * c - x1 * s;
        x[lane + 32] = x0 * s + x1 * c;
        __syncwarp();
    }
    if (job < 16) { for (int e = lane; e < 256; e += 32) qh[((long long)row * QA_HQ + job) * 256 + e] = __float2half(x[e]); }
    else if (job < 18) { for (int e = lane; e < 256; e += 32) kc[((long long)(job - 16) * cap + pos) * 256 + e] = __float2half(x[e]); }
    else if (job < 20) { for (int e = lane; e < 256; e += 32) vc[((long long)(job - 18) * cap + pos) * 256 + e] = __float2half(x[e]); }
    else if (job < 24) { for (int e = lane; e < 128; e += 32) iqs[((long long)row * QA_IH + job - 20) * 128 + e] = x[e]; }
    else { for (int e = lane; e < 128; e += 32) rawk[(long long)pos * 128 + e] = x[e]; }
}

// The pooled key of block b: the mean of its four raw keys, normed, turned to the position of its first cell.
// Block b's pooled key in a warp: the lane holds the dims 4 lane .. 4 lane + 3. The mean of the four raw keys, normed, turned to
// the position of its first cell.
__device__ __forceinline__ float4 qa_pool_key(const float* rawk, const float* kn, unsigned b, unsigned eps_bits, int lane) {
    const float4* r = (const float4*)(rawk + (long long)b * 4 * 128);
    const float4 a = r[lane], c = r[32 + lane], d = r[64 + lane], e = r[96 + lane];
    float v[4] = {(((a.x + c.x) + d.x) + e.x) * 0.25f, (((a.y + c.y) + d.y) + e.y) * 0.25f, (((a.z + c.z) + d.z) + e.z) * 0.25f, (((a.w + c.w) + d.w) + e.w) * 0.25f};
    const float ss = warp_all_sum(((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]) + v[3] * v[3]);
    const float inv = 1.0f / sqrtf(ss / 128.0f + __uint_as_float(eps_bits));
    const float4 gn = ((const float4*)kn)[lane];
    v[0] *= inv * gn.x; v[1] *= inv * gn.y; v[2] *= inv * gn.z; v[3] *= inv * gn.w;
    // dims 0 .. 31 turn with the dims 32 .. 63: lane 8 on from lane 0
    float p[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) p[i] = __shfl_xor_sync(0xffffffffu, v[i], 8);
    if (lane < 16) {
        const int i0 = 4 * (lane & 7);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const double an = (double)(4 * b) * qa_freq[i0 + i];
            const float r2 = (float)(an - 6.283185307179586 * rint(an * 0.15915494309189535));
            float s, c2;
            sincosf(r2, &s, &c2);
            v[i] = lane < 8 ? v[i] * c2 - p[i] * s : p[i] * s + v[i] * c2;
        }
    }
    return make_float4(v[0], v[1], v[2], v[3]);
}

extern "C" __global__ void __launch_bounds__(256) q4a_score(const float* iqs, const float* rawk, const float* kn, float* pool, float* score, const unsigned* ctl,
    unsigned m, unsigned stride, unsigned eps_bits) {
    __shared__ __align__(16) float qs[16][QA_IH][128];
    const unsigned pos0 = ctl[0];
    // rows go sixteen to a block row (`blockIdx.y`): a row's scores are the same whoever else is in the step
    const int r0 = 16 * blockIdx.y, mc = min((int)m - r0, 16);
    const unsigned nvmax = (pos0 + m) >> 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned b = blockIdx.x * 8 + warp;
    if (blockIdx.x * 8 >= nvmax) return;
    for (int i = threadIdx.x; i < mc * QA_IH * 32; i += 256) ((float4*)qs)[i] = ((const float4*)iqs)[(long long)r0 * QA_IH * 32 + i];
    __syncthreads();
    if (b >= nvmax) return;
    // the blocks that this step completed or changed are pooled here (and kept for the steps after); the others are kept
    float4 k;
    if (b >= (pos0 >> 2)) {
        k = qa_pool_key(rawk, kn, b, eps_bits, lane);
        ((float4*)(pool + (long long)b * 128))[lane] = k;
    } else k = ((const float4*)(pool + (long long)b * 128))[lane];
    const bool hi = (lane & 16) != 0, lo = (lane & 8) != 0;
    for (int r = 0; r < mc; r++) {
        const unsigned nv = (pos0 + r0 + r + 1) >> 2;
        float d[QA_IH];
        #pragma unroll
        for (int h = 0; h < QA_IH; h++) {
            const float4 q = ((const float4*)qs[r][h])[lane];
            d[h] = q.x * k.x;
            d[h] = fmaf(q.y, k.y, d[h]); d[h] = fmaf(q.z, k.z, d[h]); d[h] = fmaf(q.w, k.w, d[h]);
        }
        // the four heads' sums over the lanes at once: lanes 16 apart halve the heads, 8 apart halve them again
        const float s0 = hi ? d[0] : d[2], s1 = hi ? d[1] : d[3];
        const float e0 = (hi ? d[2] : d[0]) + __shfl_xor_sync(0xffffffffu, s0, 16), e1 = (hi ? d[3] : d[1]) + __shfl_xor_sync(0xffffffffu, s1, 16);
        float t = (lo ? e1 : e0) + __shfl_xor_sync(0xffffffffu, lo ? e0 : e1, 8);
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        // lanes 0, 8, 16, 24 hold the heads 0 .. 3
        float sc = 0.0f;
        #pragma unroll
        for (int h = 0; h < QA_IH; h++) sc = fmaf(fmaxf(__shfl_sync(0xffffffffu, t, 8 * h), 0.0f), 0.08838834764831845f, sc);
        if (lane == 0 && b < nv) score[(long long)(r0 + r) * stride + b] = sc;
    }
}

// inclusive scan of v over the block, its total in *tot; `ws` has 32 words. A barrier before a second use of `ws`
// is the caller's.
__device__ __forceinline__ unsigned qa_scan(unsigned v, unsigned* ws, unsigned* tot) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const unsigned u = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += u; }
    if (lane == 31) ws[warp] = v;
    __syncthreads();
    // every warp scans the 32 sums, so that one barrier is all there is
    unsigned s = ws[lane];
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const unsigned u = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += u; }
    const unsigned below = warp ? __shfl_sync(0xffffffffu, s, warp - 1) : 0u;
    if (tot) *tot = __shfl_sync(0xffffffffu, s, 31);
    return v + below;
}

// A row's blocks (at most QA_KEYS * 1024, so caches up to 36,864 cells): thread t holds the scores of the blocks 9 t .. 9 t + 8.
#define QA_KEYS 9
extern "C" __global__ void __launch_bounds__(1024) q4a_select(const float* score, unsigned* sel, unsigned* cnt, const unsigned* ctl, unsigned stride) {
    __shared__ unsigned hist[3][2048], ws[3][32], bc[3][2];
    const int row = blockIdx.x, tid = threadIdx.x;
    const unsigned pos = ctl[0] + row, nv = (pos + 1) >> 2;
    unsigned* out = sel + row * QA_SEL;
    if (nv <= QA_SEL) {
        for (unsigned i = tid; i < nv; i += 1024) out[i] = i;
        if (tid == 0) cnt[row] = nv;
        return;
    }
    const unsigned* sc = (const unsigned*)(score + (long long)row * stride);
    unsigned key[QA_KEYS];
    #pragma unroll
    for (int i = 0; i < QA_KEYS; i++) { const unsigned b = tid * QA_KEYS + i; key[i] = b < nv ? sc[b] : 0u; }
    unsigned need = QA_SEL, prefix = 0;
    const int shifts[3] = {21, 10, 0}, widths[3] = {11, 11, 10};
    for (int i = tid; i < 3 * 2048; i += 1024) (&hist[0][0])[i] = 0;
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 3; p++) {
        const int sh = shifts[p], w = widths[p];
        #pragma unroll
        for (int i = 0; i < QA_KEYS; i++) {
            if ((unsigned)(tid * QA_KEYS + i) < nv && (unsigned)(((unsigned long long)key[i]) >> (sh + w)) == prefix) atomicAdd(&hist[p][(key[i] >> sh) & ((1u << w) - 1u)], 1u);
        }
        __syncthreads();
        // the digit d with (count above d) < need <= (count above d) + hist[d]: thread i takes the bins of t = 1023 - i
        const int t = 1023 - tid;
        const unsigned h1 = hist[p][2 * t + 1], s = hist[p][2 * t] + h1;
        const unsigned incl = qa_scan(s, ws[p], 0), above = incl - s;
        if (above < need && need <= above + s) {
            if (above + h1 >= need) { bc[p][0] = 2 * t + 1; bc[p][1] = above; }
            else { bc[p][0] = 2 * t; bc[p][1] = above + h1; }
        }
        __syncthreads();
        prefix = (prefix << w) | bc[p][0];
        need -= bc[p][1];
    }
    // prefix is the key of the 512th score; `need` of the blocks that have it are taken, the lowest indices. A block
    // goes to (blocks above before it) + min(blocks equal before it, need): one scan of both counts, packed.
    unsigned gts = 0, eqs = 0;
    #pragma unroll
    for (int i = 0; i < QA_KEYS; i++) {
        const bool in = (unsigned)(tid * QA_KEYS + i) < nv;
        gts += in && key[i] > prefix; eqs += in && key[i] == prefix;
    }
    const unsigned packed = gts | (eqs << 16), before = qa_scan(packed, ws[0], 0) - packed;
    unsigned g = before & 0xFFFFu, e = before >> 16;
    #pragma unroll
    for (int i = 0; i < QA_KEYS; i++) {
        const unsigned b = tid * QA_KEYS + i;
        if (b < nv) {
            if (key[i] > prefix) { out[g + min(e, need)] = b; g++; }
            else if (key[i] == prefix) { if (e < need) out[g + e] = b; e++; }
        }
    }
    if (tid == 0) cnt[row] = QA_SEL;
}

__device__ __forceinline__ void qa_cp16(void* dst, const void* src, bool ok) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(n));
}

__device__ __forceinline__ void qa_mma(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Span (blockIdx.x) of 32 of the selected cells of row blockIdx.z for the key/value head blockIdx.y: scores of its
// 8 query heads (an MMA with the heads as rows 0..7 of M), softmax over the span, the weighted values. Gives
// the unnormalised sums, the largest score and the sum of weights of each head, for `q4a_merge`.
extern "C" __global__ void __launch_bounds__(128) q4a_attn(const __half* qh, const __half* kc, const __half* vc, const unsigned* sel, const unsigned* cnt,
    float* po, float* pml, const unsigned* ctl, unsigned cap) {
    __shared__ __align__(16) __half ks[QA_SPAN * QA_KS], vs[QA_SPAN * QA_KS];
    __shared__ __align__(16) __half ps[8 * 40];
    __shared__ int cell[QA_SPAN];
    __shared__ float wm[4][8], wl[4][8], rm[8], rl[8];
    const int row = blockIdx.z, g = blockIdx.y, span = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned pos = ctl[0] + row, nv = (pos + 1) >> 2, nb = cnt[row];
    const unsigned ncell = 4 * nb + (pos + 1 - 4 * nv);
    if ((unsigned)span * QA_SPAN >= ncell) return;
    if (tid < QA_SPAN) {
        const unsigned j = span * QA_SPAN + tid;
        cell[tid] = j >= ncell ? -1 : (j < 4 * nb ? (int)(4 * sel[row * QA_SEL + (j >> 2)] + (j & 3)) : (int)(4 * nv + (j - 4 * nb)));
    }
    __syncthreads();
    const __half* kg = kc + (long long)g * cap * 256;
    const __half* vg = vc + (long long)g * cap * 256;
    #pragma unroll
    for (int it = 0; it < 8; it++) {
        const int idx = it * 128 + tid, t = idx >> 5, c = idx & 31, cl = cell[t];
        const bool ok = cl >= 0;
        qa_cp16(ks + t * QA_KS + c * 8, kg + (long long)(ok ? cl : 0) * 256 + c * 8, ok);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    #pragma unroll
    for (int it = 0; it < 8; it++) {
        const int idx = it * 128 + tid, t = idx >> 5, c = idx & 31, cl = cell[t];
        const bool ok = cl >= 0;
        qa_cp16(vs + t * QA_KS + c * 8, vg + (long long)(ok ? cl : 0) * 256 + c * 8, ok);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n" ::: "memory");
    __syncthreads();
    // scores: warp w takes the cells 8w .. 8w+7
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const unsigned* qa = (const unsigned*)(qh + ((long long)row * QA_HQ + g * 8 + (lane >> 2)) * 256) + (lane & 3);
    const unsigned* kb = (const unsigned*)(ks + (warp * 8 + (lane >> 2)) * QA_KS) + (lane & 3);
    #pragma unroll
    for (int kk = 0; kk < 16; kk++) qa_mma(c, qa[kk * 8], 0u, qa[kk * 8 + 4], 0u, kb[kk * 8], kb[kk * 8 + 4]);
    // c[0], c[1]: head lane / 4, cells 8w + 2 (lane % 4) and the next
    const int c0 = warp * 8 + (lane & 3) * 2;
    float s0 = cell[c0] >= 0 ? c[0] * 0.0625f : __int_as_float(0xff800000), s1 = cell[c0 + 1] >= 0 ? c[1] * 0.0625f : __int_as_float(0xff800000);
    float mx = fmaxf(s0, s1);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    if ((lane & 3) == 0) wm[warp][lane >> 2] = mx;
    __syncthreads();
    if (tid < 8) rm[tid] = fmaxf(fmaxf(wm[0][tid], wm[1][tid]), fmaxf(wm[2][tid], wm[3][tid]));
    __syncthreads();
    const float m8 = rm[lane >> 2];
    const __half p0 = __float2half(__expf(s0 - m8)), p1 = __float2half(__expf(s1 - m8));
    ps[(lane >> 2) * 40 + c0] = p0; ps[(lane >> 2) * 40 + c0 + 1] = p1;
    float l = __half2float(p0) + __half2float(p1);
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    if ((lane & 3) == 0) wl[warp][lane >> 2] = l;
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    if (tid < 8) { rl[tid] = ((wl[0][tid] + wl[1][tid]) + wl[2][tid]) + wl[3][tid]; }
    // the weighted values: warp w takes the dims 64 w .. 64 w + 63
    const unsigned* pa = (const unsigned*)(ps + (lane >> 2) * 40) + (lane & 3);
    const unsigned a00 = pa[0], a02 = pa[4], a10 = pa[8], a12 = pa[12];
    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f; }
    const __half* vb = vs + (lane & 3) * 2 * QA_KS + warp * 64 + (lane >> 2);
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        #pragma unroll
        for (int ks2 = 0; ks2 < 2; ks2++) {
            const __half* v = vb + ks2 * 16 * QA_KS + nt * 8;
            const unsigned b0 = (unsigned)__half_as_ushort(v[0]) | ((unsigned)__half_as_ushort(v[QA_KS]) << 16);
            const unsigned b1 = (unsigned)__half_as_ushort(v[8 * QA_KS]) | ((unsigned)__half_as_ushort(v[9 * QA_KS]) << 16);
            qa_mma(acc[nt], ks2 ? a10 : a00, 0u, ks2 ? a12 : a02, 0u, b0, b1);
        }
    }
    const long long ob = ((((long long)row * QA_HKV + g) * QA_NSPAN + span) * 8) * 256;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const int d = warp * 64 + nt * 8 + (lane & 3) * 2;
        *(float2*)(po + ob + (long long)(lane >> 2) * 256 + d) = make_float2(acc[nt][0], acc[nt][1]);
    }
    __syncthreads();
    if (tid < 8) { const long long mb = (((long long)row * QA_HKV + g) * QA_NSPAN + span) * 8 + tid; pml[2 * mb] = rm[tid]; pml[2 * mb + 1] = rl[tid]; }
}

// Head blockIdx.x of row blockIdx.y: the spans together, times sigmoid(gate), quantised to the 16-bit planes of
// the output projection's input (the 32 values of a warp are a block, as `pq_quant2` makes it).
extern "C" __global__ void __launch_bounds__(256) q4a_merge(const float* po, const float* pml, const float* y, const unsigned* sel, const unsigned* cnt,
    signed char* qhi, signed char* qlo, float2* meta, const unsigned* ctl) {
    __shared__ float wm[QA_NSPAN + 31], wl[QA_NSPAN + 31], part[8][32];
    const int row = blockIdx.y, h = blockIdx.x >> 3, dq = blockIdx.x & 7, g = h >> 3, hi = h & 7, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const unsigned pos = ctl[0] + row, nv = (pos + 1) >> 2, ncell = 4 * cnt[row] + (pos + 1 - 4 * nv);
    const int ns = (ncell + QA_SPAN - 1) / QA_SPAN;
    const long long mb = (((long long)row * QA_HKV + g) * QA_NSPAN) * 8 + hi;
    if (tid < ns) { wm[tid] = pml[2 * (mb + tid * 8)]; wl[tid] = pml[2 * (mb + tid * 8) + 1]; }
    __syncthreads();
    // the weights of the spans: exp(m - largest) / sum
    if (tid < 32) {
        float mx = __int_as_float(0xff800000);
        for (int s = lane; s < ns; s += 32) mx = fmaxf(mx, wm[s]);
        #pragma unroll
        for (int k = 16; k > 0; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, k));
        float l = 0.0f;
        for (int s = lane; s < ns; s += 32) { const float e = __expf(wm[s] - mx); wm[s] = e; l = fmaf(wl[s], e, l); }
        const float inv = 1.0f / warp_all_sum(l);
        for (int s = lane; s < ns; s += 32) wm[s] *= inv;
    }
    __syncthreads();
    // warp w takes the spans w, w + 8, ...; their sums are added in the order of w
    const float* o = po + (((long long)row * QA_HKV + g) * QA_NSPAN * 8 + hi) * 256 + dq * 32 + lane;
    float a = 0.0f;
    #pragma unroll
    for (int s = w; s < QA_NSPAN; s += 8) if (s < ns) a = fmaf(o[(long long)s * 8 * 256], wm[s], a);
    part[w][lane] = a;
    __syncthreads();
    if (w) return;
    float t = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) t += part[k][lane];
    const float gt = y[(long long)row * QA_YW + h * 512 + 256 + dq * 32 + lane];
    const float out = t * (1.0f / (1.0f + __expf(-gt)));
    float m = fabsf(out);
    #pragma unroll
    for (int k = 16; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
    const float f = m > 0.f ? 32512.f / m : 0.f, sc = m / 32512.f;
    const int q = __float2int_rn(out * f), hq = (q + 128) >> 8;
    int sum = q;
    #pragma unroll
    for (int k = 16; k > 0; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
    const long long idx = (long long)row * 4096 + h * 256 + dq * 32 + lane, b = idx >> 5;
    qhi[idx] = (signed char)hq;
    qlo[idx] = (signed char)(q - (hq << 8));
    if (lane == 0) pq_put_factors(meta, b, sc, sc * (float)sum);
}

// `q4a_attn` for the many rows of a prompt: a block takes QA_SUP / QA_SPAN spans of a row one after another (the sums rescaled to the largest score so far), which
// leaves a fourth of the partial sums for `q4a_merge_w` to read.
extern "C" __global__ void __launch_bounds__(128) q4a_attn_w(const __half* qh, const __half* kc, const __half* vc, const unsigned* sel, const unsigned* cnt,
    float* po, float* pml, const unsigned* ctl, unsigned cap) {
    __shared__ __align__(16) __half ks[QA_SPAN * QA_KS], vs[QA_SPAN * QA_KS];
    __shared__ __align__(16) __half ps[8 * 40];
    __shared__ int cell[QA_SPAN];
    __shared__ float wm[4][8], wl[4][8], run_m[8], run_l[8];
    const int row = blockIdx.z, g = blockIdx.y, sup = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned pos = ctl[0] + row, nv = (pos + 1) >> 2, nb = cnt[row];
    const unsigned ncell = 4 * nb + (pos + 1 - 4 * nv);
    if ((unsigned)sup * QA_SUP >= ncell) return;
    if (tid < 8) { run_m[tid] = __int_as_float(0xff800000); run_l[tid] = 0.f; }
    const __half* kg = kc + (long long)g * cap * 256;
    const __half* vg = vc + (long long)g * cap * 256;
    const unsigned* qa = (const unsigned*)(qh + ((long long)row * QA_HQ + g * 8 + (lane >> 2)) * 256) + (lane & 3);
    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f; }
    for (int sub = 0; sub < QA_SUP / QA_SPAN; sub++) {
        const int span = sup * (QA_SUP / QA_SPAN) + sub;
        if ((unsigned)span * QA_SPAN >= ncell) break;
        if (tid < QA_SPAN) {
            const unsigned j = span * QA_SPAN + tid;
            cell[tid] = j >= ncell ? -1 : (j < 4 * nb ? (int)(4 * sel[row * QA_SEL + (j >> 2)] + (j & 3)) : (int)(4 * nv + (j - 4 * nb)));
        }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 8; it++) {
            const int idx = it * 128 + tid, t = idx >> 5, c = idx & 31, cl = cell[t];
            const bool ok = cl >= 0;
            qa_cp16(ks + t * QA_KS + c * 8, kg + (long long)(ok ? cl : 0) * 256 + c * 8, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        #pragma unroll
        for (int it = 0; it < 8; it++) {
            const int idx = it * 128 + tid, t = idx >> 5, c = idx & 31, cl = cell[t];
            const bool ok = cl >= 0;
            qa_cp16(vs + t * QA_KS + c * 8, vg + (long long)(ok ? cl : 0) * 256 + c * 8, ok);
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        const unsigned* kb = (const unsigned*)(ks + (warp * 8 + (lane >> 2)) * QA_KS) + (lane & 3);
        #pragma unroll
        for (int kk = 0; kk < 16; kk++) qa_mma(c, qa[kk * 8], 0u, qa[kk * 8 + 4], 0u, kb[kk * 8], kb[kk * 8 + 4]);
        const int c0 = warp * 8 + (lane & 3) * 2;
        const float s0 = cell[c0] >= 0 ? c[0] * 0.0625f : __int_as_float(0xff800000), s1 = cell[c0 + 1] >= 0 ? c[1] * 0.0625f : __int_as_float(0xff800000);
        float mx = fmaxf(s0, s1);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        if ((lane & 3) == 0) wm[warp][lane >> 2] = mx;
        __syncthreads();
        const int h = lane >> 2;
        const float mo = run_m[h], mt = fmaxf(fmaxf(wm[0][h], wm[1][h]), fmaxf(wm[2][h], wm[3][h])), mn = fmaxf(mo, mt);
        const float alpha = mo == __int_as_float(0xff800000) ? 0.f : __expf(mo - mn);
        const __half p0 = __float2half(__expf(s0 - mn)), p1 = __float2half(__expf(s1 - mn));
        ps[h * 40 + c0] = p0; ps[h * 40 + c0 + 1] = p1;
        float l = __half2float(p0) + __half2float(p1);
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        if ((lane & 3) == 0) wl[warp][h] = l;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (tid < 8) {
            const float mo2 = run_m[tid], mt2 = fmaxf(fmaxf(wm[0][tid], wm[1][tid]), fmaxf(wm[2][tid], wm[3][tid])), mn2 = fmaxf(mo2, mt2);
            const float al2 = mo2 == __int_as_float(0xff800000) ? 0.f : __expf(mo2 - mn2);
            run_l[tid] = run_l[tid] * al2 + (((wl[0][tid] + wl[1][tid]) + wl[2][tid]) + wl[3][tid]);
            run_m[tid] = mn2;
        }
        const unsigned* pa = (const unsigned*)(ps + h * 40) + (lane & 3);
        const unsigned a00 = pa[0], a02 = pa[4], a10 = pa[8], a12 = pa[12];
        const __half* vb = vs + (lane & 3) * 2 * QA_KS + warp * 64 + (lane >> 2);
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            acc[nt][0] *= alpha; acc[nt][1] *= alpha;
            #pragma unroll
            for (int ks2 = 0; ks2 < 2; ks2++) {
                const __half* v = vb + ks2 * 16 * QA_KS + nt * 8;
                const unsigned b0 = (unsigned)__half_as_ushort(v[0]) | ((unsigned)__half_as_ushort(v[QA_KS]) << 16);
                const unsigned b1 = (unsigned)__half_as_ushort(v[8 * QA_KS]) | ((unsigned)__half_as_ushort(v[9 * QA_KS]) << 16);
                qa_mma(acc[nt], ks2 ? a10 : a00, 0u, ks2 ? a12 : a02, 0u, b0, b1);
            }
        }
        __syncthreads();
    }
    const long long ob = ((((long long)row * QA_HKV + g) * QA_NSUP + sup) * 8) * 256;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const int d = warp * 64 + nt * 8 + (lane & 3) * 2;
        *(float2*)(po + ob + (long long)(lane >> 2) * 256 + d) = make_float2(acc[nt][0], acc[nt][1]);
    }
    if (tid < 8) { const long long mb = (((long long)row * QA_HKV + g) * QA_NSUP + sup) * 8 + tid; pml[2 * mb] = run_m[tid]; pml[2 * mb + 1] = run_l[tid]; }
}

// `q4a_attn_w` with the keys and values in one buffer: a block takes QA_SUP / QA_SPAN spans of a row one after another (the sums rescaled to the largest score so far), which
// leaves a fourth of the partial sums for `q4a_merge_w` to read.
extern "C" __global__ void __launch_bounds__(128) q4a_attn_w1(const __half* qh, const __half* kc, const __half* vc, const unsigned* sel, const unsigned* cnt,
    float* po, float* pml, const unsigned* ctl, unsigned cap) {
    __shared__ __align__(16) __half ks[QA_SPAN * QA_KS];
    __half* const vs = ks;                                      // the values take the keys' place once the scores are made: 18 KB a block, five to an SM
    __shared__ __align__(16) __half ps[8 * 40];
    __shared__ int cell[QA_SPAN];
    __shared__ float wm[4][8], wl[4][8], run_m[8], run_l[8];
    const int row = blockIdx.z, g = blockIdx.y, sup = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned pos = ctl[0] + row, nv = (pos + 1) >> 2, nb = cnt[row];
    const unsigned ncell = 4 * nb + (pos + 1 - 4 * nv);
    if ((unsigned)sup * QA_SUP >= ncell) return;
    if (tid < 8) { run_m[tid] = __int_as_float(0xff800000); run_l[tid] = 0.f; }
    const __half* kg = kc + (long long)g * cap * 256;
    const __half* vg = vc + (long long)g * cap * 256;
    const unsigned* qa = (const unsigned*)(qh + ((long long)row * QA_HQ + g * 8 + (lane >> 2)) * 256) + (lane & 3);
    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f; }
    for (int sub = 0; sub < QA_SUP / QA_SPAN; sub++) {
        const int span = sup * (QA_SUP / QA_SPAN) + sub;
        if ((unsigned)span * QA_SPAN >= ncell) break;
        if (tid < QA_SPAN) {
            const unsigned j = span * QA_SPAN + tid;
            cell[tid] = j >= ncell ? -1 : (j < 4 * nb ? (int)(4 * sel[row * QA_SEL + (j >> 2)] + (j & 3)) : (int)(4 * nv + (j - 4 * nb)));
        }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 8; it++) {
            const int idx = it * 128 + tid, t = idx >> 5, c = idx & 31, cl = cell[t];
            const bool ok = cl >= 0;
            qa_cp16(ks + t * QA_KS + c * 8, kg + (long long)(ok ? cl : 0) * 256 + c * 8, ok);
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        const unsigned* kb = (const unsigned*)(ks + (warp * 8 + (lane >> 2)) * QA_KS) + (lane & 3);
        #pragma unroll
        for (int kk = 0; kk < 16; kk++) qa_mma(c, qa[kk * 8], 0u, qa[kk * 8 + 4], 0u, kb[kk * 8], kb[kk * 8 + 4]);
        const int c0 = warp * 8 + (lane & 3) * 2;
        const float s0 = cell[c0] >= 0 ? c[0] * 0.0625f : __int_as_float(0xff800000), s1 = cell[c0 + 1] >= 0 ? c[1] * 0.0625f : __int_as_float(0xff800000);
        float mx = fmaxf(s0, s1);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        if ((lane & 3) == 0) wm[warp][lane >> 2] = mx;
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 8; it++) {
            const int idx = it * 128 + tid, t = idx >> 5, c = idx & 31, cl = cell[t];
            const bool ok = cl >= 0;
            qa_cp16(vs + t * QA_KS + c * 8, vg + (long long)(ok ? cl : 0) * 256 + c * 8, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        const int h = lane >> 2;
        const float mo = run_m[h], mt = fmaxf(fmaxf(wm[0][h], wm[1][h]), fmaxf(wm[2][h], wm[3][h])), mn = fmaxf(mo, mt);
        const float alpha = mo == __int_as_float(0xff800000) ? 0.f : __expf(mo - mn);
        const __half p0 = __float2half(__expf(s0 - mn)), p1 = __float2half(__expf(s1 - mn));
        ps[h * 40 + c0] = p0; ps[h * 40 + c0 + 1] = p1;
        float l = __half2float(p0) + __half2float(p1);
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        if ((lane & 3) == 0) wl[warp][h] = l;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (tid < 8) {
            const float mo2 = run_m[tid], mt2 = fmaxf(fmaxf(wm[0][tid], wm[1][tid]), fmaxf(wm[2][tid], wm[3][tid])), mn2 = fmaxf(mo2, mt2);
            const float al2 = mo2 == __int_as_float(0xff800000) ? 0.f : __expf(mo2 - mn2);
            run_l[tid] = run_l[tid] * al2 + (((wl[0][tid] + wl[1][tid]) + wl[2][tid]) + wl[3][tid]);
            run_m[tid] = mn2;
        }
        const unsigned* pa = (const unsigned*)(ps + h * 40) + (lane & 3);
        const unsigned a00 = pa[0], a02 = pa[4], a10 = pa[8], a12 = pa[12];
        const __half* vb = vs + (lane & 3) * 2 * QA_KS + warp * 64 + (lane >> 2);
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            acc[nt][0] *= alpha; acc[nt][1] *= alpha;
            #pragma unroll
            for (int ks2 = 0; ks2 < 2; ks2++) {
                const __half* v = vb + ks2 * 16 * QA_KS + nt * 8;
                const unsigned b0 = (unsigned)__half_as_ushort(v[0]) | ((unsigned)__half_as_ushort(v[QA_KS]) << 16);
                const unsigned b1 = (unsigned)__half_as_ushort(v[8 * QA_KS]) | ((unsigned)__half_as_ushort(v[9 * QA_KS]) << 16);
                qa_mma(acc[nt], ks2 ? a10 : a00, 0u, ks2 ? a12 : a02, 0u, b0, b1);
            }
        }
        __syncthreads();
    }
    const long long ob = ((((long long)row * QA_HKV + g) * QA_NSUP + sup) * 8) * 256;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const int d = warp * 64 + nt * 8 + (lane & 3) * 2;
        *(float2*)(po + ob + (long long)(lane >> 2) * 256 + d) = make_float2(acc[nt][0], acc[nt][1]);
    }
    if (tid < 8) { const long long mb = (((long long)row * QA_HKV + g) * QA_NSUP + sup) * 8 + tid; pml[2 * mb] = run_m[tid]; pml[2 * mb + 1] = run_l[tid]; }
}

extern "C" __global__ void __launch_bounds__(256) q4a_merge_w(const float* po, const float* pml, const float* y, const unsigned* sel, const unsigned* cnt,
    signed char* qhi, signed char* qlo, float2* meta, const unsigned* ctl) {
    __shared__ float wm[QA_NSUP + 31], wl[QA_NSUP + 31], part[8][32];
    const int row = blockIdx.y, h = blockIdx.x >> 3, dq = blockIdx.x & 7, g = h >> 3, hi = h & 7, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const unsigned pos = ctl[0] + row, nv = (pos + 1) >> 2, ncell = 4 * cnt[row] + (pos + 1 - 4 * nv);
    const int ns = (ncell + QA_SUP - 1) / QA_SUP;
    const long long mb = (((long long)row * QA_HKV + g) * QA_NSUP) * 8 + hi;
    if (tid < ns) { wm[tid] = pml[2 * (mb + tid * 8)]; wl[tid] = pml[2 * (mb + tid * 8) + 1]; }
    __syncthreads();
    // the weights of the spans: exp(m - largest) / sum
    if (tid < 32) {
        float mx = __int_as_float(0xff800000);
        for (int s = lane; s < ns; s += 32) mx = fmaxf(mx, wm[s]);
        #pragma unroll
        for (int k = 16; k > 0; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, k));
        float l = 0.0f;
        for (int s = lane; s < ns; s += 32) { const float e = __expf(wm[s] - mx); wm[s] = e; l = fmaf(wl[s], e, l); }
        const float inv = 1.0f / warp_all_sum(l);
        for (int s = lane; s < ns; s += 32) wm[s] *= inv;
    }
    __syncthreads();
    // warp w takes the spans w, w + 8, ...; their sums are added in the order of w
    const float* o = po + (((long long)row * QA_HKV + g) * QA_NSUP * 8 + hi) * 256 + dq * 32 + lane;
    float a = 0.0f;
    #pragma unroll
    for (int s = w; s < QA_NSUP; s += 8) if (s < ns) a = fmaf(o[(long long)s * 8 * 256], wm[s], a);
    part[w][lane] = a;
    __syncthreads();
    if (w) return;
    float t = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) t += part[k][lane];
    const float gt = y[(long long)row * QA_YW + h * 512 + 256 + dq * 32 + lane];
    const float out = t * (1.0f / (1.0f + __expf(-gt)));
    float m = fabsf(out);
    #pragma unroll
    for (int k = 16; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
    const float f = m > 0.f ? 32512.f / m : 0.f, sc = m / 32512.f;
    const int q = __float2int_rn(out * f), hq = (q + 128) >> 8;
    int sum = q;
    #pragma unroll
    for (int k = 16; k > 0; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
    const long long idx = (long long)row * 4096 + h * 256 + dq * 32 + lane, b = idx >> 5;
    qhi[idx] = (signed char)hq;
    qlo[idx] = (signed char)(q - (hq << 8));
    if (lane == 0) pq_put_factors(meta, b, sc, sc * (float)sum);
}
"#;

pub const NAMES: &[&str] = &["q4_hc_down_1", "q4_hc_down_2", "q4_hc_down_4", "q4_hc_up_1", "q4_hc_up_2", "q4_hc_up_4", "q4_hc_init",
    "q4a_idx", "q4a_prep", "q4a_score", "q4a_select", "q4a_attn", "q4a_merge", "q4a_attn_w", "q4a_attn_w1", "q4a_merge_w"];
