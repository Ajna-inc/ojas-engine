//! The routed-expert layer (`crate::experts`): router, choice of experts, their gate, up and down
//! products and the weighted sum, over whole expert tensors in the planar formats of `crate::pq`.
//!
//! | entry           | does                                                                     | launch |
//! |-----------------|--------------------------------------------------------------------------|--------|
//! | `exp_route_few` | scores, the chosen experts and their weights, the rows in 16 bits, and (from two rows on) the (row, expert) pairs sorted by expert | `[ceil(outputs / 2) + 1, M]`, 64 |
//! | `exp_route`     | the same in tiles, for many rows                                         | `[ceil(outputs / 16) + 1, ceil(M / 16)]`, 256 |
//! | `exp_route_wide` | the same in larger tiles                                              | `[ceil(outputs / 32) + 1, ceil(M / 32)]`, 512 |
//! | `exp_gu1`       | one row: `silu(gate) * up` of the chosen experts and the shared one, in 16 bits | a block 32 outputs, 256 |
//! | `exp_down1`     | one row: the weighted sum of their down products                         | a warp an output |
//! | `exp_gu<R>`     | many rows: the same, a block for up to 8 R rows of one expert | shared blocks, then items x tiles; 128 R |
//! | `exp_down<R>`   | the down products, a row for each pair                                   | the same |
//! | `exp_gu_f<R>`, `exp_down_f<R>` | two to four rows: the same, in the structure of one row, the weights read once for the rows that chose an expert | a block 32 (64) outputs of an item, 256 (128) |
//! | `exp_combine`   | their weighted sum                                                       | 1-D over M * d / 4 |
//!
//! A row has the same bits in every form and beside any other rows: activations are block fixed
//! point of 16 bits (`pq_quant2`), a 32-block's sum is an exact integer, the scaled block sums are
//! added in the `PqChains` order of `pq_few`, and the experts in the order of their scores. The
//! router is f32, its products added in 32 chains by both forms.
//!
//! The last block of a routing launch to finish does what needs all of the scores, so that this
//! takes no launch of its own; `ctl` holds the counts, which return to zero.

/// The block decoders of `pq` and the functions of its 16-bit quantiser, which this family shares.
pub fn shared() -> String {
    let body = super::pq::BODY;
    let cut = |from: &str, to: &str| {
        let s = &body[body.find(from).expect("a part of `pq`")..];
        &s[..s.find(to).expect("its end")]
    };
    format!("{}{}{}{}", format!("{}{}", super::pq_few::PAST_L1, super::pq_few::decoders()), cut("// ---- activation quantisers", "extern \"C\" __global__ void pq_quant1"),
            cut("// hi in [-127", "extern \"C\" __global__ void pq_quant2"),
            cut("template <int P>\n__device__ __forceinline__ void pq_store_quad", "// rmsnorm_m;"))
}

pub const BODY: &str = r#"
template <int F> struct PqChains { static constexpr int N = (F == PQ_4K || F == PQ_XS || F == PQ_NL) ? 8 : 16; };
#define EXP_EACH(f, DO) switch (f) { case PQ_4K: DO(PQ_4K) break; case PQ_5K: DO(PQ_5K) break; case PQ_6K: DO(PQ_6K) break; \
    case PQ_XS: DO(PQ_XS) break; case PQ_NL: DO(PQ_NL) break; case PQ_80: DO(PQ_80) break; }

// ---- router ----------------------------------------------------------------------------------
#define EXP_INF __int_as_float(0x7f800000)
#define EXP_SIGMOID 1
#define EXP_NORM 2
#define EXP_BIAS 4
#define EXP_SGATE 8

// Whether this block is the last of `total` to get here; it then sees all that the others wrote.
__device__ __forceinline__ bool exp_last(unsigned* count, unsigned total, int* flag) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        *flag = atomicInc(count, total - 1) == total - 1;
    }
    __syncthreads();
    const bool last = *flag;
    if (last) __threadfence();
    return last;
}

// 32 values of a row in 16 bits
__device__ __forceinline__ void exp_quant_cell(const float* x, long long b, signed char* hi, signed char* lo, float2* meta) {
    float v[32]; unsigned oh[8], ol[8]; int sh, sl;
    const float mx = pq_load32(x + b * 32, v), s = pq_split(v, mx, oh, ol, sh, sl);
    pq_put32(hi + b * 32, oh); pq_put32(lo + b * 32, ol);
    pq_put_factors(meta, b, s, s * (float)(sh * 256 + sl));
}

// A warp: the k experts of one row and their weights, in falling order of score, equal scores by
// number. wgt[k] is the shared expert's factor. `key`: room for E values.
__device__ __forceinline__ void exp_topk(const float* logit, const float* bias, float* key, int* ids, float* wgt, int E, int k, int flags, float scale) {
    const int lane = threadIdx.x & 31;
    float mx = -EXP_INF;
    for (int e0 = lane; e0 < E; e0 += 256) {
        float ls[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) if (e0 + 32 * i < E) ls[i] = logit[e0 + 32 * i];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
        const int e = e0 + 32 * i;
        if (e >= E) break;
        float l = ls[i];
        if (!(flags & EXP_SIGMOID)) mx = fmaxf(mx, l);
        else l = 1.f / (1.f + expf(-l));
        if (flags & EXP_BIAS) l += bias[e];
        key[e] = l;
        }
    }
    float all = 1.f;
    if (!(flags & EXP_SIGMOID)) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (!(flags & EXP_NORM)) {
            all = 0.f;
            for (int e = lane; e < E; e += 32) all += expf(logit[e] - mx);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) all += __shfl_xor_sync(0xffffffffu, all, o);
        }
    }
    float mine = 0.f, sum = 0.f;                       // lane j keeps the weight of choice j
    float bv = -EXP_INF; int bi = E;                   // the best of the lane's own scores
    auto best = [&]() {
        bv = -EXP_INF; bi = E;
        for (int e = lane; e < E; e += 32) { const float v = key[e]; if (v > bv) { bv = v; bi = e; } }
    };
    __syncwarp();
    best();
    for (int j = 0; j < k; j++) {
        float top = bv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        const unsigned who = __ballot_sync(0xffffffffu, bv == top);
        int win = who ? __ffs(who) - 1 : 0, id = __shfl_sync(0xffffffffu, bi, win);
        if (who & (who - 1)) {                         // equal scores: the lowest number
            id = bv == top ? bi : E;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) id = min(id, __shfl_xor_sync(0xffffffffu, id, o));
            win = id & 31;
        }
        id = min(id, E - 1);                           // scores that are no numbers choose something
        const float l = logit[id], p = (flags & EXP_SIGMOID) ? 1.f / (1.f + expf(-l)) : expf(l - mx);
        if (lane == 0) ids[j] = id;
        if (lane == j) mine = p;
        sum += p;
        if (lane == win) { key[id] = -EXP_INF; best(); }
    }
    if (lane < k) wgt[lane] = scale * (mine / ((flags & EXP_NORM) ? sum : all));
    if (lane == k) wgt[k] = (flags & EXP_SGATE) ? 1.f / (1.f + expf(-logit[E])) : 1.f;
}

// Router rows are E experts, then the shared expert's gate where there is one. A lane is a chain:
// it adds the products of every 32nd group of four.
// The pairs p = row * k + choice sorted by expert: `list`, and `item` = (expert, first place in
// the list, pairs) of at most R pairs each; ctl[0] their number.
__device__ __forceinline__ void exp_group(int* mem, const int* ids, int* list, int4* item, unsigned* ctl, int P, int E, int R) {
    int *cnt = mem, *cur = mem + 512, *off = mem + 1024, *iof = mem + 1536;
    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31;
    for (int e = tid; e < 512; e += T) cnt[e] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += T) atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    if (tid < 32) {
        int a0 = 0, b0 = 0;
        for (int e = lane; e < 512; e += 32) {
            const int c = e < E ? cnt[e] : 0, t = (c + R - 1) / R;
            int a = c, b = t;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, a, o), v = __shfl_up_sync(0xffffffffu, b, o);
                if (lane >= o) { a += u; b += v; }
            }
            off[e] = cur[e] = a0 + a - c; iof[e] = b0 + b - t;
            a0 += __shfl_sync(0xffffffffu, a, 31); b0 += __shfl_sync(0xffffffffu, b, 31);
        }
        if (lane == 0) ctl[0] = b0;
    }
    __syncthreads();
    for (int e = tid; e < E; e += T)
        for (int i = 0; i * R < cnt[e]; i++) item[iof[e] + i] = make_int4(e, off[e] + i * R, min(R, cnt[e] - i * R), 0);
    for (int p = tid; p < P; p += T) list[atomicAdd(&cur[ids[p]], 1)] = p;
}

// a block takes two scores of one row; the last column of blocks quantises
extern "C" __global__ void __launch_bounds__(64) exp_route_few(const float* x, const float* g, const float* bias, float* logit, int* ids, float* wgt,
    signed char* hi, signed char* lo, float2* meta, unsigned* ctl, int* list, int4* item, int d, int E, int k, int flags, float scale, int M, int R) {
    __shared__ int mem[2048];
    __shared__ int flag;
    const int lane = threadIdx.x & 31, rows = E + ((flags & EXP_SGATE) ? 1 : 0), nb = (rows + 1) / 2, m = blockIdx.y;
    if ((int)blockIdx.x == nb) {
        for (int b = threadIdx.x; b < d / 32; b += 64) exp_quant_cell(x, (long long)m * (d / 32) + b, hi, lo, meta);
        return;
    }
    const int e = 2 * blockIdx.x + (threadIdx.x >> 5);
    logit += (long long)m * (E + 1);
    if (e < rows) {
        float s = 0.f;
        const float4 *gr = (const float4*)(g + (long long)e * d), *xr = (const float4*)(x + (long long)m * d);
        for (int q = lane; q < d / 4; q += 512) {      // sixteen loads on their way at a time
            float4 a[16], b[16];
            #pragma unroll
            for (int i = 0; i < 16; i++) if (q + 32 * i < d / 4) { b[i] = __ldg(gr + q + 32 * i); a[i] = __ldg(xr + q + 32 * i); }
            #pragma unroll
            for (int i = 0; i < 16; i++) if (q + 32 * i < d / 4) {
                s = fmaf(a[i].x, b[i].x, s); s = fmaf(a[i].y, b[i].y, s); s = fmaf(a[i].z, b[i].z, s); s = fmaf(a[i].w, b[i].w, s);
            }
        }
        s = warp_sum(s);
        if (lane == 0) logit[e] = s;
    }
    if (!exp_last(ctl + 2 + m, nb, &flag)) return;
    if (threadIdx.x < 32) exp_topk(logit, bias, (float*)mem, ids + m * k, wgt + m * (k + 1), E, k, flags, scale);
    if (M > 1 && exp_last(ctl + 1, M, &flag)) exp_group(mem, ids, list, item, ctl, M * k, E, R);
}

// Q rows by Q scores a block, a warp XW of the rows by eight of the scores
#define EXP_ROUTE_ARGS const float* x, const float* g, const float* bias, float* logit, int* ids, float* wgt, \
    signed char* hi, signed char* lo, float2* meta, unsigned* ctl, int* list, int4* item, int d, int E, int k, int flags, float scale, int M, int R
template <int Q, int XW, int T>
__device__ __forceinline__ void exp_route_tile(float (*mem)[Q][132], int* flag, EXP_ROUTE_ARGS) {
    constexpr int XG = Q / XW, SETS = 2 * Q * 32 / T;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rows = E + ((flags & EXP_SGATE) ? 1 : 0), nb = (rows + Q - 1) / Q, m0 = Q * blockIdx.y, mr = min(Q, M - m0);
    if ((int)blockIdx.x == nb) {
        for (int b = tid; b < mr * (d / 32); b += T) exp_quant_cell(x, (long long)m0 * (d / 32) + b, hi, lo, meta);
        return;
    }
    const int e0 = Q * blockIdx.x, xr = XW * (warp % XG), gr = 8 * (warp / XG);
    float acc[XW][8];
    #pragma unroll
    for (int i = 0; i < 8 * XW; i++) acc[i >> 3][i & 7] = 0.f;
    float4 v[SETS];
    auto fetch = [&](int k0) {
        #pragma unroll
        for (int s = 0; s < SETS; s++) {               // fours of the rows of X, then of G
            const int c = tid + T * s, r = (c >> 5) % Q, q = c & 31;
            const bool isg = c >= Q * 32;
            const int row = isg ? e0 + r : m0 + r, lim = isg ? rows : M;
            v[s] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (row < lim) v[s] = __ldg((const float4*)((isg ? g : x) + (long long)row * d + k0) + q);
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < d; k0 += 128) {
        #pragma unroll
        for (int s = 0; s < SETS; s++) {
            const int c = tid + T * s;
            *(float4*)&mem[c >= Q * 32][(c >> 5) % Q][4 * (c & 31)] = v[s];
        }
        __syncthreads();
        if (k0 + 128 < d) fetch(k0 + 128);
        float4 a[XW];
        #pragma unroll
        for (int i = 0; i < XW; i++) a[i] = *(const float4*)&mem[0][xr + i][4 * lane];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const float4 b = *(const float4*)&mem[1][gr + j][4 * lane];
            #pragma unroll
            for (int i = 0; i < XW; i++) {
                float s = acc[i][j];
                s = fmaf(a[i].x, b.x, s); s = fmaf(a[i].y, b.y, s); s = fmaf(a[i].z, b.z, s); s = fmaf(a[i].w, b.w, s);
                acc[i][j] = s;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < XW; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const float s = warp_sum(acc[i][j]);
            if (lane == 0 && xr + i < mr && e0 + gr + j < rows) logit[(long long)(m0 + xr + i) * (E + 1) + e0 + gr + j] = s;
        }
    if (!exp_last(ctl + 2 + blockIdx.y, nb, flag)) return;
    // the tiles are done with: 2 KB for each of the first eight warps
    float* keys = (float*)mem;
    if (warp < 8)
        for (int r = warp; r < mr; r += 8)
            exp_topk(logit + (long long)(m0 + r) * (E + 1), bias, keys + 512 * warp, ids + (m0 + r) * k, wgt + (m0 + r) * (k + 1), E, k, flags, scale);
    if (exp_last(ctl + 1, gridDim.y, flag)) exp_group((int*)keys, ids, list, item, ctl, M * k, E, R);
}
#define EXP_ROUTE(NAME, Q, XW, T, PER) \
extern "C" __global__ void __launch_bounds__(T, PER) NAME(EXP_ROUTE_ARGS) { \
    __shared__ __align__(16) float mem[2][Q][132]; \
    __shared__ int flag; \
    exp_route_tile<Q, XW, T>(mem, &flag, x, g, bias, logit, ids, wgt, hi, lo, meta, ctl, list, item, d, E, k, flags, scale, M, R); \
}
EXP_ROUTE(exp_route, 16, 4, 256, 2)
EXP_ROUTE(exp_route_wide, 32, 8, 512, 1)

// ---- one row ---------------------------------------------------------------------------------

// A 32-block of weights by one of activations: the scaled sum, without the minus-term.
template <int F>
__device__ __forceinline__ float exp_dot(const PqB<F>& w, const unsigned* xh, const unsigned* xl, float& c) {
    unsigned o[8]; float a0, a1;
    w.words(o);
    w.scale(a0, a1, c);
    int sh[2] = {0, 0}, sl[2] = {0, 0};
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int p = PqB<F>::HALVES ? i >> 2 : 0;
        sh[p] = __dp4a((int)o[i], (int)xh[i], sh[p]);
        sl[p] = __dp4a((int)o[i], (int)xl[i], sl[p]);
    }
    float t = a0 * (float)(sh[0] * 256 + sl[0]);
    if (PqB<F>::HALVES) t = fmaf(a1, (float)(sh[1] * 256 + sl[1]), t);
    return t;
}

#define EXP_W4(p) const unsigned char* p##0, const unsigned char* p##1, const unsigned char* p##2, const unsigned char* p##3
#define EXP_PQW(p) {p##0, p##1, p##2, p##3}

__device__ __forceinline__ float exp_silu(float g, float u) { return (g / (1.0f + expf(-g))) * u; }

// A lane's step of a row of W: a 32-block's sum joins its chain, chains going from lane to lane as in
// `pq_line`, G lanes to a row.
template <int F, int G>
__device__ __forceinline__ float exp_chain(float acc, float t, float c, float m0, float m1, bool in) {
    constexpr int C = PqChains<F>::N;
    const int lane = threadIdx.x & 31, l = lane & (G - 1), base = lane - l;
    #pragma unroll
    for (int r = 0; r < G / C; r++) {
        if (l / C == r && in) {
            acc = fmaf(m0, t, acc);
            if (PqB<F>::OFFSET) acc = fmaf(c, m1, acc);
        }
        if (G > C) acc = __shfl_sync(0xffffffffu, acc, base + ((l - C) & (G - 1)));
    }
    return acc;
}
template <int F, int G>
__device__ __forceinline__ float exp_fold(float acc) {
    const int lane = threadIdx.x & 31, l = lane & (G - 1), base = lane - l;
    #pragma unroll
    for (int h = PqChains<F>::N / 2; h > 0; h >>= 1) acc += __shfl_sync(0xffffffffu, acc, base + ((l + h) & (G - 1)));
    return acc;
}
struct ExpCell { unsigned h[8], l[8]; float m0, m1; };
__device__ __forceinline__ ExpCell exp_cell(const signed char* hi, const signed char* lo, const float2* meta, long long b) {
    const uint4 h0 = __ldg((const uint4*)hi + 2 * b), h1 = __ldg((const uint4*)hi + 2 * b + 1);
    const uint4 l0 = __ldg((const uint4*)lo + 2 * b), l1 = __ldg((const uint4*)lo + 2 * b + 1);
    const float* f = pq_factors(meta, b);
    return {{h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w}, {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w}, __ldg(f), __ldg(f + 8)};
}

// 32 neighbouring outputs from weight row `row` on, by the block's warps in turn; silu(gate) * up to `sv`
template <int F>
__device__ __forceinline__ void exp_gu_line(const PqW& wg, const PqW& wu, const signed char* hi, const signed char* lo, const float2* meta,
    long long row, int nb, float* sv) {
    const int lane = threadIdx.x & 31, warps = blockDim.x >> 5, steps = (nb + 31) / 32;
    PqB<F> g, u, gn, un;
    auto fetch = [&](int n, int s) {
        const int b = 32 * s + lane;
        if (b < nb) { gn.fetch(wg, (row + n) * nb + b); un.fetch(wu, (row + n) * nb + b); }
    };
    int n = threadIdx.x >> 5;
    fetch(n, 0);
    float ag = 0.f, au = 0.f;
    for (int s = 0; n < 32; ) {
        g = gn; u = un;                                // the next step's bytes are on their way
        const int s1 = s + 1 < steps ? s + 1 : 0, n1 = s1 ? n : n + warps, b = 32 * s + lane;
        if (n1 < 32) fetch(n1, s1);
        float tg = 0.f, tu = 0.f, cg = 0.f, cu = 0.f, m0 = 0.f, m1 = 0.f;
        if (b < nb) {
            const ExpCell x = exp_cell(hi, lo, meta, b);
            tg = exp_dot<F>(g, x.h, x.l, cg); tu = exp_dot<F>(u, x.h, x.l, cu);
            m0 = x.m0; m1 = x.m1;
        }
        ag = exp_chain<F, 32>(ag, tg, cg, m0, m1, b < nb); au = exp_chain<F, 32>(au, tu, cu, m0, m1, b < nb);
        if (!s1) {
            ag = exp_fold<F, 32>(ag); au = exp_fold<F, 32>(au);
            if (lane == 0) sv[n] = exp_silu(ag, au);
            ag = au = 0.f;
        }
        s = s1; n = n1;
    }
}

// A block makes 32 outputs of one expert and leaves them in 16 bits: k rows of N, then the shared expert's Ns.
extern "C" __global__ void __launch_bounds__(256, 2) exp_gu1(const signed char* hi, const signed char* lo, const float2* meta, const int* ids,
    signed char* ohi, signed char* olo, float2* ometa, EXP_W4(g), EXP_W4(u), EXP_W4(sg), EXP_W4(su), int K, int N, int k, int F0, int Ns, int Fs) {
    __shared__ __align__(16) float sv[32];
    const int o = 32 * blockIdx.x, nb = K >> 5;
    const bool sh = o >= k * N;
    if (o >= k * N + Ns) return;
    const PqW wg = sh ? PqW EXP_PQW(sg) : PqW EXP_PQW(g), wu = sh ? PqW EXP_PQW(su) : PqW EXP_PQW(u);
    const long long row = sh ? o - k * N : (long long)ids[o / N] * N + o % N;
    #define DO(F) exp_gu_line<F>(wg, wu, hi, lo, meta, row, nb, sv);
    EXP_EACH(sh ? Fs : F0, DO)
    #undef DO
    __syncthreads();
    if (threadIdx.x >= 32) return;
    const int q = threadIdx.x & 7;
    const float v[4] = {sv[4 * q], sv[4 * q + 1], sv[4 * q + 2], sv[4 * q + 3]};
    pq_store_quad<2>(v, threadIdx.x < 8, blockIdx.x, ohi, olo, ometa);
}

// The warp's output row n of `cnt` experts by their rows of activations, from 32-block `at` on: G lanes to an expert.
template <int F, int G>
__device__ __forceinline__ void exp_down_line(const PqW& w, const signed char* hi, const signed char* lo, const float2* meta, const int* ids, const float* wgt,
    int cnt, int d, int n, int nb, int at, float& y) {
    constexpr int P = 32 / G;
    const int lane = threadIdx.x & 31, l = lane & (G - 1), part = lane / G, steps = (nb + G - 1) / G;
    PqB<F> cur, nxt;
    auto fetch = [&](int j, int s) {
        const int b = G * s + l;
        if (j < cnt && b < nb) nxt.fetch(w, ((long long)(ids ? ids[j] : 0) * d + n) * nb + b);
    };
    fetch(part, 0);
    float acc = 0.f;
    for (int j = part, s = 0; j - part < cnt; ) {
        cur = nxt;
        const int s1 = s + 1 < steps ? s + 1 : 0, j1 = s1 ? j : j + P, b = G * s + l;
        fetch(j1, s1);
        const bool in = j < cnt && b < nb;
        float t = 0.f, c = 0.f, m0 = 0.f, m1 = 0.f;
        if (in) {
            const ExpCell x = exp_cell(hi, lo, meta, at + (long long)j * nb + b);
            t = exp_dot<F>(cur, x.h, x.l, c);
            m0 = x.m0; m1 = x.m1;
        }
        acc = exp_chain<F, G>(acc, t, c, m0, m1, in);
        if (!s1) {
            acc = exp_fold<F, G>(acc);
            #pragma unroll
            for (int p = 0; p < P; p++) {
                const float v = __shfl_sync(0xffffffffu, acc, p * G);
                if (j - part + p < cnt) y = fmaf(wgt[j - part + p], v, y);
            }
            acc = 0.f;
        }
        s = s1; j = j1;
    }
}

extern "C" __global__ void __launch_bounds__(64) exp_down1(const signed char* hi, const signed char* lo, const float2* meta, const int* ids, const float* wgt, float* out,
    EXP_W4(w), EXP_W4(s), int N, int d, int k, int F0, int Ns, int Fs, int accum) {
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), nb = N >> 5;
    if (n >= d) return;
    const PqW w = EXP_PQW(w), ws = EXP_PQW(s);
    float y = 0.f;
    #define DO(F) if (nb <= 16) exp_down_line<F, 16>(w, hi, lo, meta, ids, wgt, k, d, n, nb, 0, y); else exp_down_line<F, 32>(w, hi, lo, meta, ids, wgt, k, d, n, nb, 0, y);
    EXP_EACH(F0, DO)
    #undef DO
    if (Ns) {
        #define DO(F) exp_down_line<F, 32>(ws, hi, lo, meta, nullptr, wgt + k, 1, d, n, Ns >> 5, k * nb, y);
        EXP_EACH(Fs, DO)
        #undef DO
    }
    if ((threadIdx.x & 31) == 0) out[n] = accum ? out[n] + y : y;
}

// ---- two to four rows, in the structure of one --------------------------------------------------
// The weights of an expert are read once for the rows that chose it (an item of `exp_group`), by the
// same lanes, in the same order of 32-blocks as `exp_gu1` and `exp_down1`: each row keeps its own
// chains, so a row's sums are those of the one-row kernels bit for bit.

// A 32-block of weights decoded once, for every row's dot product.
struct ExpDec { unsigned o[8]; float a0, a1, c; };
template <int F>
__device__ __forceinline__ ExpDec exp_dec(const PqB<F>& w) {
    ExpDec d;
    w.words(d.o);
    w.scale(d.a0, d.a1, d.c);
    return d;
}
// `exp_dot` on weights decoded before
template <int F>
__device__ __forceinline__ float exp_dotd(const ExpDec& d, const unsigned* xh, const unsigned* xl) {
    int sh[2] = {0, 0}, sl[2] = {0, 0};
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int p = PqB<F>::HALVES ? i >> 2 : 0;
        sh[p] = __dp4a((int)d.o[i], (int)xh[i], sh[p]);
        sl[p] = __dp4a((int)d.o[i], (int)xl[i], sl[p]);
    }
    float t = d.a0 * (float)(sh[0] * 256 + sl[0]);
    if (PqB<F>::HALVES) t = fmaf(d.a1, (float)(sh[1] * 256 + sl[1]), t);
    return t;
}

// `exp_gu_line` for `cnt` (at most RR) rows whose activations start at cell xb[r]
template <int F, int RR>
__device__ __forceinline__ void exp_gu_line_f(const PqW& wg, const PqW& wu, const signed char* hi, const signed char* lo, const float2* meta,
    long long row, int nb, const long long* xb, int cnt, float (*sv)[32]) {
    const int lane = threadIdx.x & 31, warps = blockDim.x >> 5, steps = (nb + 31) / 32;
    PqB<F> g, u, gn, un;
    auto fetch = [&](int n, int s) {
        const int b = 32 * s + lane;
        if (b < nb) { gn.fetch(wg, (row + n) * nb + b); un.fetch(wu, (row + n) * nb + b); }
    };
    int n = threadIdx.x >> 5;
    fetch(n, 0);
    float ag[RR], au[RR];
    #pragma unroll
    for (int r = 0; r < RR; r++) ag[r] = au[r] = 0.f;
    for (int s = 0; n < 32; ) {
        g = gn; u = un;
        const int s1 = s + 1 < steps ? s + 1 : 0, n1 = s1 ? n : n + warps, b = 32 * s + lane;
        if (n1 < 32) fetch(n1, s1);
        float tg[RR], tu[RR], cg[RR], cu[RR], m0[RR], m1[RR];
        #pragma unroll
        for (int r = 0; r < RR; r++) tg[r] = tu[r] = cg[r] = cu[r] = m0[r] = m1[r] = 0.f;
        if (b < nb) {
            const ExpDec dg = exp_dec<F>(g), du = exp_dec<F>(u);
            #pragma unroll
            for (int r = 0; r < RR; r++) if (r < cnt) {
                const ExpCell x = exp_cell(hi, lo, meta, xb[r] + b);
                tg[r] = exp_dotd<F>(dg, x.h, x.l); cg[r] = dg.c;
                tu[r] = exp_dotd<F>(du, x.h, x.l); cu[r] = du.c;
                m0[r] = x.m0; m1[r] = x.m1;
            }
        }
        #pragma unroll
        for (int r = 0; r < RR; r++) if (r < cnt) {
            ag[r] = exp_chain<F, 32>(ag[r], tg[r], cg[r], m0[r], m1[r], b < nb); au[r] = exp_chain<F, 32>(au[r], tu[r], cu[r], m0[r], m1[r], b < nb);
        }
        if (!s1) {
            #pragma unroll
            for (int r = 0; r < RR; r++) if (r < cnt) {
                ag[r] = exp_fold<F, 32>(ag[r]); au[r] = exp_fold<F, 32>(au[r]);
                if (lane == 0) sv[r][n] = exp_silu(ag[r], au[r]);
                ag[r] = au[r] = 0.f;
            }
        }
        s = s1; n = n1;
    }
}

// `exp_down_line` for `cnt` rows of one expert: a warp makes P = 32 / G outputs at a time, 16 outputs from `n0` on;
// the lane of each output's group that holds its sum writes the product of every row to row `place` of `out`.
template <int F, int G, int RR>
__device__ __forceinline__ void exp_down_line_f(const PqW& w, const signed char* hi, const signed char* lo, const float2* meta, long long row0, int n0, int N,
    int nb, const long long* xb, const long long* pl, int cnt, float* out) {
    constexpr int P = 32 / G, PER = 16 / P;
    const int lane = threadIdx.x & 31, l = lane & (G - 1), part = lane / G, steps = (nb + G - 1) / G;
    PqB<F> cur, nxt;
    auto fetch = [&](int i, int s) {
        const int b = G * s + l, n = n0 + i * P + part;
        if (i < PER && b < nb && n < N) nxt.fetch(w, (row0 + n) * nb + b);
    };
    fetch(0, 0);
    float acc[RR];
    #pragma unroll
    for (int r = 0; r < RR; r++) acc[r] = 0.f;
    for (int i = 0, s = 0; i < PER; ) {
        cur = nxt;
        const int s1 = s + 1 < steps ? s + 1 : 0, i1 = s1 ? i : i + 1, b = G * s + l, n = n0 + i * P + part;
        fetch(i1, s1);
        const bool in = b < nb && n < N;
        float t[RR], c[RR], m0[RR], m1[RR];
        #pragma unroll
        for (int r = 0; r < RR; r++) t[r] = c[r] = m0[r] = m1[r] = 0.f;
        if (in) {
            const ExpDec d = exp_dec<F>(cur);
            #pragma unroll
            for (int r = 0; r < RR; r++) if (r < cnt) {
                const ExpCell x = exp_cell(hi, lo, meta, xb[r] + b);
                t[r] = exp_dotd<F>(d, x.h, x.l); c[r] = d.c;
                m0[r] = x.m0; m1[r] = x.m1;
            }
        }
        #pragma unroll
        for (int r = 0; r < RR; r++) if (r < cnt) acc[r] = exp_chain<F, G>(acc[r], t[r], c[r], m0[r], m1[r], in);
        if (!s1) {
            #pragma unroll
            for (int r = 0; r < RR; r++) if (r < cnt) {
                acc[r] = exp_fold<F, G>(acc[r]);
                if (l == 0 && n < N) out[pl[r] * N + n] = acc[r];
                acc[r] = 0.f;
            }
        }
        s = s1; i = i1;
    }
}

// ---- many rows -------------------------------------------------------------------------------
// A warp multiplies 16 rows of W by eight rows of activations, all chains of them, so that a row's
// sums meet in registers. A block has 4 * CG warps: 64 rows of W by 8 * CG rows of activations, in
// steps of 256 of K.
template <int F, int CG> struct ExpMem {
    static constexpr int T = 128 * CG, NR = 64, NB = 8, ST = NB * 8 + 4;
    unsigned W[NR * ST], X[2][8 * CG * ST];
    float2 Ws[NB][NR], Xs[NB][8 * CG];
};
// what a block works on: `cnt` places from `list` on (or from `first` on, without a list)
struct ExpWork { const int* list; int first, cnt; long long row0; int n0, N; };

// Activations in 16 bits: rows of a width, 32 values to an entry of `meta`.
struct ExpAct { signed char *hi, *lo; float2* meta; };
__device__ __forceinline__ ExpAct exp_from(const ExpAct& x, long long values) { return {x.hi + values, x.lo + values, x.meta + values / 32}; }

// The activations are row `place / div` of x for each place. GLU: rows of W are eight of gate, eight
// of up, by turns, and silu(gate) * up goes to row `place` of `ox` in 16 bits. Else W is `wa` and the
// products go to row `place` of `oy`.
template <int F, int CG, bool GLU>
__device__ __forceinline__ void exp_tile(ExpMem<F, CG>& sm, const ExpWork& a, const PqW& wa, const PqW& wb,
    const ExpAct& x, int div, const ExpAct& ox, float* oy, int K) {
    constexpr int T = ExpMem<F, CG>::T, NB = 8, NR = 64, KS = 256, ST = ExpMem<F, CG>::ST, C = PqChains<F>::N, WSETS = NR * NB / T;
    constexpr int CELLS = 8 * CG * NB * 2, SETS = CELLS / T;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, j2 = 2 * (lane & 3);
    const int nb = K >> 5, rg = (warp & 3) * 16, cg = warp >> 2;
    auto place = [&](int c) { return a.list ? a.list[a.first + c] : a.first + c; };
    auto outrow = [&](int r) { return a.n0 + (GLU ? (r >> 4) * 8 + (r & 7) : r); };
    PqB<F> wf[WSETS]; long long wrow[WSETS];
    #pragma unroll
    for (int s = 0; s < WSETS; s++) { const int r = (tid + T * s) / NB; wrow[s] = (a.row0 + min(outrow(r), a.N - 1)) * nb; }
    uint4 xq[SETS][2]; float2 mf[SETS]; int xrow[SETS];
    #pragma unroll
    for (int s = 0; s < SETS; s++) {
        const int m = (tid + T * s) / (2 * NB);
        xrow[s] = m < a.cnt ? place(m) / div : -1;
    }
    auto fetch = [&](int k) {
        #pragma unroll
        for (int s = 0; s < WSETS; s++) { const int r = (tid + T * s) / NB; wf[s].fetch(!GLU || !(r & 8) ? wa : wb, wrow[s] + (k >> 5) + tid % NB); }
        #pragma unroll
        for (int s = 0; s < SETS; s++) {
            const int c = tid + T * s;                 // 16 bytes of both planes
            xq[s][0] = xq[s][1] = make_uint4(0u, 0u, 0u, 0u); mf[s] = make_float2(0.f, 0.f);
            if (xrow[s] < 0) continue;
            const long long at = (long long)xrow[s] * nb + (k >> 5) + (c >> 1) % NB;
            xq[s][0] = __ldg((const uint4*)x.hi + 2 * at + (c & 1)); xq[s][1] = __ldg((const uint4*)x.lo + 2 * at + (c & 1));
            if (!(c & 1)) { const float* f = pq_factors(x.meta, at); mf[s] = make_float2(__ldg(f), __ldg(f + 8)); }
        }
    };
    auto put = [&]() {
        #pragma unroll
        for (int s = 0; s < WSETS; s++) {
            const int r = (tid + T * s) / NB, b = tid % NB;
            unsigned o[8]; float a0, a1, c0;
            wf[s].words(o);
            wf[s].scale(a0, a1, c0);
            uint4* d = (uint4*)(sm.W + r * ST + 8 * b);
            d[0] = make_uint4(o[0], o[1], o[2], o[3]);
            d[1] = make_uint4(o[4], o[5], o[6], o[7]);
            sm.Ws[b][r] = make_float2(a0, PqB<F>::HALVES ? a1 : c0);
        }
        #pragma unroll
        for (int s = 0; s < SETS; s++) {
            const int c = tid + T * s, m = c / (2 * NB), b = (c >> 1) % NB, h = c & 1;
            *((uint4*)(sm.X[0] + m * ST + 8 * b) + h) = xq[s][0];
            *((uint4*)(sm.X[1] + m * ST + 8 * b) + h) = xq[s][1];
            if (h == 0) sm.Xs[b][m] = mf[s];
        }
    };
    float acc[C][4];
    #pragma unroll
    for (int i = 0; i < 4 * C; i++) acc[i >> 2][i & 3] = 0.f;
    // the products of the step's block bk, which go to chain `ch`
    auto product = [&](const int bk, const int ch) {
        unsigned p[4], b[4];
        const unsigned* ap = sm.W + (rg + (lane & 15)) * ST + bk * 8 + (lane >> 4) * 4;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(p[0]), "=r"(p[1]), "=r"(p[2]), "=r"(p[3]) : "r"((unsigned)__cvta_generic_to_shared(ap)));
        const unsigned* bp = sm.X[lane >> 4] + ((lane & 7) + 8 * cg) * ST + bk * 8 + ((lane >> 3) & 1) * 4;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"((unsigned)__cvta_generic_to_shared(bp)));
        const float2 ws[2] = {sm.Ws[bk][rg + g], sm.Ws[bk][rg + 8 + g]};
        const float4 xs = *(const float4*)&sm.Xs[bk][8 * cg + j2];
        float v[2][4];
        #pragma unroll
        for (int hv = 0; hv < (PqB<F>::HALVES ? 2 : 1); hv++) {
            const unsigned p0 = hv == 1 ? 0u : p[0], p1 = hv == 1 ? 0u : p[1];
            const unsigned p2 = PqB<F>::HALVES && hv == 0 ? 0u : p[2], p3 = PqB<F>::HALVES && hv == 0 ? 0u : p[3];
            int h[4] = {0, 0, 0, 0};
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(h[0]), "+r"(h[1]), "+r"(h[2]), "+r"(h[3]) : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(b[0]), "r"(b[1]));
            #pragma unroll
            for (int c = 0; c < 4; c++) h[c] <<= 8;
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(h[0]), "+r"(h[1]), "+r"(h[2]), "+r"(h[3]) : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(b[2]), "r"(b[3]));
            #pragma unroll
            for (int c = 0; c < 4; c++) v[hv][c] = (float)h[c];
        }
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            const float2 s = ws[c >> 1];
            float t = s.x * v[0][c];
            if (PqB<F>::HALVES) t = fmaf(s.y, v[1][c], t);
            float& o = acc[ch][c];
            o = fmaf(t, (c & 1) ? xs.z : xs.x, o);
            if (PqB<F>::OFFSET) o = fmaf(s.y, (c & 1) ? xs.w : xs.y, o);
        }
    };
    fetch(0);
    // the chain numbers are constants in each call: `acc` must stay in registers
    #define EXP_STEP(c0) { \
        put(); \
        __syncthreads(); \
        k += KS; \
        if (k < K) fetch(k); \
        product(0, c0); product(1, c0 + 1); product(2, c0 + 2); product(3, c0 + 3); \
        product(4, c0 + 4); product(5, c0 + 5); product(6, c0 + 6); product(7, c0 + 7); \
        __syncthreads(); \
    }
    for (int k = 0; k < K; ) {
        EXP_STEP(0)
        if constexpr (C == 16) { if (k < K) EXP_STEP(8) }   // sixteen chains take their blocks in two steps
    }
    #undef EXP_STEP
    float v[4];
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        // written out: a loop that halves its bound would keep `acc` out of the registers
        if constexpr (C == 16) {
            #pragma unroll
            for (int p = 0; p < 8; p++) acc[p][c] += acc[p + 8][c];
        }
        #pragma unroll
        for (int p = 0; p < 4; p++) acc[p][c] += acc[p + 4][c];
        acc[0][c] += acc[2][c]; acc[1][c] += acc[3][c];
        v[c] = acc[0][c] + acc[1][c];
    }
    if (GLU) {
        // a block's 32 outputs of a row are one 32-block of the next activations
        float* sp = (float*)&sm;
        #pragma unroll
        for (int c = 0; c < 2; c++) sp[(8 * cg + j2 + c) * 32 + outrow(rg + g) - a.n0] = exp_silu(v[c], v[2 + c]);
        __syncthreads();
        const int m = tid >> 3;
        if (warp >= 2 * CG) return;
        const float4 f = *(const float4*)(sp + 4 * tid);
        const float q[4] = {f.x, f.y, f.z, f.w};
        const bool in = m < a.cnt;
        pq_store_quad<2>(q, in, in ? ((long long)place(m) * a.N + a.n0) >> 5 : 0, ox.hi, ox.lo, ox.meta);
        return;
    }
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        const int m = 8 * cg + j2 + c;
        if (m >= a.cnt) continue;
        float* o = oy + (long long)place(m) * a.N;
        const int n = a.n0 + rg + g;
        if (n < a.N) o[n] = v[c];
        if (n + 8 < a.N) o[n + 8] = v[2 + c];
    }
}

// The blocks of a launch: the shared expert's, by tiles of its rows, then those of the items.
// `out` is M * k rows of N, then M of Ns; TILE output rows a block.
#define EXP_FIND(R, TILE) \
    const int st = Ns ? (Ns + (TILE) - 1) / (TILE) : 0, sb = st * ((M + (R) - 1) / (R)), nt = (N + (TILE) - 1) / (TILE); \
    ExpWork a; \
    const int b = blockIdx.x; \
    const bool sh = b < sb; \
    if (sh) { \
        a.list = nullptr; a.first = b / st * (R); a.cnt = min((R), M - a.first); a.row0 = 0; a.n0 = b % st * (TILE); a.N = Ns; \
    } else { \
        const int i = (b - sb) / nt; \
        if (i >= (int)*ctl) return; \
        const int4 it = item[i]; \
        a.list = list; a.first = it.y; a.cnt = it.z; a.row0 = (long long)it.x * N; a.n0 = (b - sb) % nt * (TILE); a.N = N; \
    }
#define EXP_GU(CG) \
extern "C" __global__ void __launch_bounds__(128 * CG, CG == 1 ? 3 : 4 / CG) exp_gu_##CG(signed char* hi, signed char* lo, float2* meta, const unsigned* ctl, \
    const int4* item, const int* list, signed char* ohi, signed char* olo, float2* ometa, EXP_W4(g), EXP_W4(u), EXP_W4(sg), EXP_W4(su), int K, int N, int k, int F0, int Ns, int Fs, int M) { \
    __shared__ __align__(16) union { char a[sizeof(ExpMem<PQ_4K, CG>)], b[sizeof(ExpMem<PQ_80, CG>)]; } mem; \
    EXP_FIND(8 * CG, 32) \
    const PqW wa = sh ? PqW EXP_PQW(sg) : PqW EXP_PQW(g), wb = sh ? PqW EXP_PQW(su) : PqW EXP_PQW(u); \
    const ExpAct x = {hi, lo, meta}, out = exp_from({ohi, olo, ometa}, sh ? (long long)M * k * N : 0); \
    EXP_EACH(sh ? Fs : F0, EXP_GU_DO_##CG) \
}
#define EXP_GU_DO_1(F) exp_tile<F, 1, true>(*(ExpMem<F, 1>*)&mem, a, wa, wb, x, sh ? 1 : k, out, nullptr, K);
#define EXP_GU_DO_4(F) exp_tile<F, 4, true>(*(ExpMem<F, 4>*)&mem, a, wa, wb, x, sh ? 1 : k, out, nullptr, K);
#define EXP_GU_DO_2(F) exp_tile<F, 2, true>(*(ExpMem<F, 2>*)&mem, a, wa, wb, x, sh ? 1 : k, out, nullptr, K);
EXP_GU(1)
EXP_GU(2)
EXP_GU(4)

// N is the width of the activations here as there, d that of the outputs
#define EXP_DOWN(CG) \
extern "C" __global__ void __launch_bounds__(128 * CG, CG == 1 ? 3 : 4 / CG) exp_down_##CG(signed char* hi, signed char* lo, float2* meta, const unsigned* ctl, const int4* item, const int* list, float* y, \
    EXP_W4(w), EXP_W4(s), int Kx, int N, int k, int F0, int Ks, int Fs, int M) { \
    __shared__ __align__(16) union { char a[sizeof(ExpMem<PQ_4K, CG>)], b[sizeof(ExpMem<PQ_80, CG>)]; } mem; \
    const int Ns = Ks ? N : 0; \
    EXP_FIND(8 * CG, 64) \
    const PqW wa = sh ? PqW EXP_PQW(s) : PqW EXP_PQW(w); \
    const ExpAct x = exp_from({hi, lo, meta}, sh ? (long long)M * k * Kx : 0); \
    float* out = sh ? y + (long long)M * k * N : y; \
    const int K = sh ? Ks : Kx; \
    EXP_EACH(sh ? Fs : F0, EXP_DOWN_DO_##CG) \
}
#define EXP_DOWN_DO_1(F) exp_tile<F, 1, false>(*(ExpMem<F, 1>*)&mem, a, wa, wa, x, 1, x, out, K);
#define EXP_DOWN_DO_4(F) exp_tile<F, 4, false>(*(ExpMem<F, 4>*)&mem, a, wa, wa, x, 1, x, out, K);
#define EXP_DOWN_DO_2(F) exp_tile<F, 2, false>(*(ExpMem<F, 2>*)&mem, a, wa, wa, x, 1, x, out, K);
EXP_DOWN(1)
EXP_DOWN(2)
EXP_DOWN(4)

// Two to four rows: a block takes 32 outputs of one item (the rows that chose an expert, or the shared expert's rows), in the structure of `exp_gu1`.
#define EXP_GU_F(RR) \
extern "C" __global__ void __launch_bounds__(128, 4) exp_gu_f##RR(signed char* hi, signed char* lo, float2* meta, const unsigned* ctl, \
    const int4* item, const int* list, signed char* ohi, signed char* olo, float2* ometa, EXP_W4(g), EXP_W4(u), EXP_W4(sg), EXP_W4(su), int K, int N, int k, int F0, int Ns, int Fs, int M) { \
    __shared__ __align__(16) float sv[4][32]; \
    EXP_FIND(RR, 32) \
    const PqW wa = sh ? PqW EXP_PQW(sg) : PqW EXP_PQW(g), wb = sh ? PqW EXP_PQW(su) : PqW EXP_PQW(u); \
    const ExpAct out = exp_from({ohi, olo, ometa}, sh ? (long long)M * k * N : 0); \
    const int nb = K >> 5, div = sh ? 1 : k; \
    long long xb[RR], pl[RR]; \
    _Pragma("unroll") \
    for (int r = 0; r < RR; r++) { pl[r] = r < a.cnt ? (a.list ? a.list[a.first + r] : a.first + r) : 0; xb[r] = (pl[r] / div) * nb; } \
    EXP_EACH(sh ? Fs : F0, EXP_GU_F_DO_##RR) \
    __syncthreads(); \
    if (threadIdx.x >= 32) return; \
    const int m = threadIdx.x >> 3; \
    const float4 f = *(const float4*)(&sv[0][0] + 4 * threadIdx.x); \
    const float q[4] = {f.x, f.y, f.z, f.w}; \
    const bool in = m < a.cnt; \
    long long plm = 0; \
    _Pragma("unroll") \
    for (int r = 0; r < RR; r++) if (m == r) plm = pl[r]; \
    const long long cell = in ? (plm * a.N + a.n0) >> 5 : 0; \
    pq_store_quad<2>(q, in, cell, out.hi, out.lo, out.meta); \
}
#define EXP_GU_F_DO_2(F) exp_gu_line_f<F, 2>(wa, wb, hi, lo, meta, a.row0 + a.n0, nb, xb, a.cnt, sv);
#define EXP_GU_F_DO_4(F) exp_gu_line_f<F, 4>(wa, wb, hi, lo, meta, a.row0 + a.n0, nb, xb, a.cnt, sv);
EXP_GU_F(2)
EXP_GU_F(4)

// ... and 64 outputs of one item to a block of four warps, in that of `exp_down1`; the products go to `y` as in `exp_down_<R>`.
#define EXP_DOWN_F(RR) \
extern "C" __global__ void __launch_bounds__(128) exp_down_f##RR(signed char* hi, signed char* lo, float2* meta, const unsigned* ctl, const int4* item, const int* list, float* y, \
    EXP_W4(w), EXP_W4(s), int Kx, int N, int k, int F0, int Ks, int Fs, int M) { \
    const int Ns = Ks ? N : 0; \
    EXP_FIND(RR, 64) \
    const PqW wa = sh ? PqW EXP_PQW(s) : PqW EXP_PQW(w); \
    const ExpAct x = exp_from({hi, lo, meta}, sh ? (long long)M * k * Kx : 0); \
    float* out = sh ? y + (long long)M * k * N : y; \
    const int K = sh ? Ks : Kx, nb = K >> 5; \
    long long xb[RR], pl[RR]; \
    _Pragma("unroll") \
    for (int r = 0; r < RR; r++) { pl[r] = r < a.cnt ? (a.list ? a.list[a.first + r] : a.first + r) : 0; xb[r] = pl[r] * nb; } \
    const int n0 = a.n0 + 16 * (threadIdx.x >> 5); \
    EXP_EACH(sh ? Fs : F0, EXP_DOWN_F_DO_##RR) \
}
#define EXP_DOWN_F_DO_2(F) if (sh || nb > 16) exp_down_line_f<F, 32, 2>(wa, x.hi, x.lo, x.meta, a.row0, n0, a.N, nb, xb, pl, a.cnt, out); \
    else exp_down_line_f<F, 16, 2>(wa, x.hi, x.lo, x.meta, a.row0, n0, a.N, nb, xb, pl, a.cnt, out);
#define EXP_DOWN_F_DO_4(F) if (sh || nb > 16) exp_down_line_f<F, 32, 4>(wa, x.hi, x.lo, x.meta, a.row0, n0, a.N, nb, xb, pl, a.cnt, out); \
    else exp_down_line_f<F, 16, 4>(wa, x.hi, x.lo, x.meta, a.row0, n0, a.N, nb, xb, pl, a.cnt, out);
EXP_DOWN_F(2)
EXP_DOWN_F(4)

extern "C" __global__ void exp_combine(const float* y, const float* wgt, float* out, int d, int k, int shared, int M, int accum) {
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int m = (int)(q / (d / 4)), i = (int)(q % (d / 4));
    if (m >= M) return;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int j0 = 0; j0 < k + shared; j0 += 9) {
        float4 v[9]; float w[9];
        #pragma unroll
        for (int q = 0; q < 9; q++) if (j0 + q < k + shared) {
            const int j = j0 + q;
            v[q] = __ldg((const float4*)(y + (j < k ? (long long)m * k + j : (long long)M * k + m) * d) + i);
            w[q] = __ldg(wgt + (long long)m * (k + 1) + j);
        }
        #pragma unroll
        for (int q = 0; q < 9; q++) if (j0 + q < k + shared) {
            s.x = fmaf(w[q], v[q].x, s.x); s.y = fmaf(w[q], v[q].y, s.y); s.z = fmaf(w[q], v[q].z, s.z); s.w = fmaf(w[q], v[q].w, s.w);
        }
    }
    float4* o = (float4*)(out + (long long)m * d) + i;
    if (accum) { const float4 p = *o; s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w; }
    *o = s;
}
"#;

pub const NAMES: &[&str] = &["exp_route_few", "exp_route", "exp_route_wide", "exp_gu1", "exp_down1", "exp_gu_1", "exp_gu_2", "exp_gu_4", "exp_down_1", "exp_down_2", "exp_down_4", "exp_gu_f2", "exp_gu_f4", "exp_down_f2", "exp_down_f4", "exp_combine"];
