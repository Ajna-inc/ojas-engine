//! One to eight rows of activations through a planar block-quantised weight (`crate::pq`): the
//! matmuls of decode steps, draft steps and batched verifies.
//!
//! * `pq_line` takes one row with the int8 dot product, a lane to each 32-block: no shared memory
//!   and no barriers. It runs at the memory's rate.
//! * `pq_few` takes the int8 tensor cores. A product costs the same for one column as for eight
//!   and the weights are read once, so a launch takes about the same time at any row count.
//!
//! Activations and block factors (`pq_factors`) are those of `pq_gemv*`: 16 bits, `x = s * (256 * hi + lo)`, an exact integer sum
//! per 32-block. A row's result has the same bits in every form and at every row count: the
//! scaled block sums are added in the same `PqChains` order everywhere. So a batched verify
//! computes exactly what one-row steps compute.
//!
//! | entry               | buffers                              | scalars              | launch |
//! |---------------------|--------------------------------------|----------------------|--------|
//! | `pq_line_<fmt>`     | hi, lo, meta, nib, ext, hdr, dd, y   | K, N, M, ldy, accum  | `[ceil(N / warps)]`, 32 or 64 |
//! | `pq_few_<fmt>`      | the same                             | the same             | `[ceil(N / (256 / chains))]`, 256 |
//! | `pq_few_wide_<fmt>` | the same                             | the same             | `[ceil(N / 32)]`, 512; 16 chains only |
//! | `pq_few_groups`     | hi, lo, meta, y, 3 x (nib, ext, hdr, dd) | K, M, ldy, accum, 3 x (format, column, columns) | the groups' blocks together, 256 |
//! | `pq_few_groups_wide` | the same                            | the same             | the groups' blocks together, 512 |
//! | `pq_line_groups`    | the same                             | the same             | the groups' blocks together, 32 or 64 |
//!
//! `pq_line2_` (and `_groups`): `pq_line` for two rows, the weights read once, each row with its own chains. (Three and four rows
//! were measured slower than `pq_few`: 0.213 ms against 0.135 at four rows of 34816 x 5120, so `pq_line<F, 3>` and `<F, 4>` have no kernels.)
//!
//! `K % 256 == 0`; `M <= 8`, 1 for `pq_line`.

/// The block decoders of `pq`, which this family shares.
pub fn decoders() -> &'static str {
    super::pq::BODY.split("// ---- activation quantisers").next().expect("the decoders come first")
}

/// On Blackwell weights are read past the L1, which then keeps the activations that the blocks of
/// an SM share: at sixteen rows those are more bytes than the weights.
pub const PAST_L1: &str = r#"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ uint4 past_l1(const uint4* p) { uint4 v; asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ uint2 past_l1(const uint2* p) { uint2 v; asm volatile("ld.global.cg.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
__device__ __forceinline__ unsigned past_l1(const unsigned* p) { unsigned v; asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ unsigned short past_l1(const unsigned short* p) { unsigned short v; asm volatile("ld.global.cg.b16 %0, [%1];" : "=h"(v) : "l"(p)); return v; }
#define PQ_LD past_l1
#endif
"#;

pub const BODY: &str = r#"
// A row of W is summed in PQ_CHAINS chains, block b in chain b % PQ_CHAINS, and the chains fold
// in halves. Both forms below do exactly that, so they give the same bits.
template <int F> struct PqChains { static constexpr int N = (F == PQ_4K || F == PQ_XS || F == PQ_NL) ? 8 : 16; };

// The shared memory of a pq_few block of T threads: tiles of W and X, then their factors.
template <int F, int T = 256> struct PqFewMem {
    static constexpr int NB = PqChains<F>::N, NR = T / NB, ST = NB * 8 + 4;
    unsigned W[NR * ST], X[2][8 * ST];
    float2 Ws[NB][NR], Xs[NB][8];
};

// Block `blk` of the launch over the weight `w`. AHEAD > 1: the L2 is asked for weights that many
// steps before they are read, for long rows of which a block holds few bytes at a time.
template <int F, int AHEAD = 0, int T>
__device__ __forceinline__ void pq_few(PqFewMem<F, T>& sm, const int blk, const signed char* hi, const signed char* lo, const float2* meta,
    const PqW& w, float* y, int K, int N, int M, int ldy, int accum) {
    // a step: NR rows of W, NB 32-blocks of each, one block a thread. A warp multiplies 16 rows by
    // two of the blocks; PARTS warps share a row.
    constexpr int NB = PqChains<F>::N, NR = T / NB, KS = NB * 32, RG = NR / 16, PARTS = NB / 2, WST = PqFewMem<F, T>::ST, XST = WST;
    auto& sW = sm.W; auto& sX = sm.X; auto& sWs = sm.Ws; auto& sXs = sm.Xs;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, j2 = 2 * (lane & 3);
    const int n0 = blk * NR, nb = K >> 5;
    const int rg = (warp % RG) * 16, part = warp / RG;
    // the thread's block of W, and of X: 16 bytes of one plane
    const int wr = tid / NB, wb = tid % NB;
    const int xm = (tid >> 1) / (NB), xb = (tid >> 1) % NB, xp = tid & 1;
    PqB<F> wf;
    uint4 xh, xl; float2 mf;
    // KS * 8 * 2 bytes of X are KS uint4: threads below 8 * NB take one block's half of both planes
    auto ask = [&](int k) {
        if (k >= K || wb % (F == PQ_80 ? 4 : 8)) return;
        const long long ib = (long long)min(n0 + wr, N - 1) * nb + (k >> 5) + wb;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(w.nib + (F == PQ_80 ? 32 : 16) * ib));
        if (wb) return;
        if (F == PQ_5K || F == PQ_6K) asm volatile("prefetch.global.L2 [%0];" :: "l"(w.ext + (F == PQ_6K ? 8 : 4) * ib));
        asm volatile("prefetch.global.L2 [%0];" :: "l"(w.hdr + (F == PQ_XS ? 1 : 2) * ib));
    };
    auto fetch = [&](int k) {
        if constexpr (AHEAD > 1) ask(k + AHEAD * KS);
        // K may end inside a step: the blocks past it multiply zeros
        wf.fetch(w, (long long)min(n0 + wr, N - 1) * nb + min((k >> 5) + wb, nb - 1));
        if (xm < M && (k >> 5) + xb < nb) {
            const long long at = (long long)xm * K + k + 32 * xb + 16 * xp;
            xh = __ldg((const uint4*)(hi + at)); xl = __ldg((const uint4*)(lo + at));
            if (xp == 0) { const float* f = pq_factors(meta, (long long)xm * nb + (k >> 5) + xb); mf = make_float2(__ldg(f), __ldg(f + 8)); }
        } else {
            xh = xl = make_uint4(0u, 0u, 0u, 0u); mf = make_float2(0.f, 0.f);
        }
    };
    auto put = [&]() {
        unsigned o[8]; float a0, a1, c;
        wf.words(o);
        wf.scale(a0, a1, c);
        uint4* d = (uint4*)(sW + wr * WST + 8 * wb);
        d[0] = make_uint4(o[0], o[1], o[2], o[3]);
        d[1] = make_uint4(o[4], o[5], o[6], o[7]);
        sWs[wb][wr] = make_float2(a0, PqB<F>::HALVES ? a1 : c);
        if (xm < 8) {
            *(uint4*)(sX[0] + xm * XST + 8 * xb + 4 * xp) = xh;
            *(uint4*)(sX[1] + xm * XST + 8 * xb + 4 * xp) = xl;
            if (xp == 0) sXs[xb][xm] = mf;
        }
    };
    float acc[2][4];                                   // chains 2 * part and 2 * part + 1
    #pragma unroll
    for (int a = 0; a < 2; a++)
        #pragma unroll
        for (int c = 0; c < 4; c++) acc[a][c] = 0.f;
    auto compute = [&]() {
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const int bk = part * 2 + i;
            unsigned a[4], b[4];
            const unsigned* ap = sW + (rg + (lane & 15)) * WST + bk * 8 + (lane >> 4) * 4;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"((unsigned)__cvta_generic_to_shared(ap)));
            const unsigned* bp = sX[lane >> 4] + (lane & 7) * XST + bk * 8 + ((lane >> 3) & 1) * 4;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"((unsigned)__cvta_generic_to_shared(bp)));
            const float2 ws[2] = {sWs[bk][rg + g], sWs[bk][rg + 8 + g]};
            const float4 xs = *(const float4*)&sXs[bk][j2];
            float v[2][4];
            #pragma unroll
            for (int hv = 0; hv < (PqB<F>::HALVES ? 2 : 1); hv++) {
                const unsigned a0 = hv == 1 ? 0u : a[0], a1 = hv == 1 ? 0u : a[1];
                const unsigned a2 = PqB<F>::HALVES && hv == 0 ? 0u : a[2], a3 = PqB<F>::HALVES && hv == 0 ? 0u : a[3];
                int h[4] = {0, 0, 0, 0};
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(h[0]), "+r"(h[1]), "+r"(h[2]), "+r"(h[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[0]), "r"(b[1]));
                #pragma unroll
                for (int c = 0; c < 4; c++) h[c] <<= 8;
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(h[0]), "+r"(h[1]), "+r"(h[2]), "+r"(h[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[2]), "r"(b[3]));
                #pragma unroll
                for (int c = 0; c < 4; c++) v[hv][c] = (float)h[c];
            }
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                const float2 s = ws[c >> 1];
                float t = s.x * v[0][c];
                if (PqB<F>::HALVES) t = fmaf(s.y, v[1][c], t);
                acc[i][c] = fmaf(t, (c & 1) ? xs.z : xs.x, acc[i][c]);
                if (PqB<F>::OFFSET) acc[i][c] = fmaf(s.y, (c & 1) ? xs.w : xs.y, acc[i][c]);
            }
        }
    };
    #pragma unroll
    for (int p = 1; p < AHEAD; p++) ask(p * KS);
    fetch(0);
    for (int k = 0; k < K; k += KS) {
        put();
        __syncthreads();
        if (k + KS < K) fetch(k + KS);
        compute();
        __syncthreads();
    }
    // the parts of a row meet in the shared W tile
    float* sp = (float*)sW;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        float* d = sp + ((part * NR + rg + (c >> 1) * 8 + g) * 8 + j2 + (c & 1)) * 2;
        d[0] = acc[0][c]; d[1] = acc[1][c];
    }
    __syncthreads();
    if (part) return;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        const int r = rg + (c >> 1) * 8 + g, m = j2 + (c & 1), n = n0 + r;
        if (m >= M || n >= N) continue;
        float v[PARTS][2];
        #pragma unroll
        for (int p = 0; p < PARTS; p++) {
            const float* d = sp + ((p * NR + r) * 8 + m) * 2;
            v[p][0] = d[0]; v[p][1] = d[1];
        }
        #pragma unroll
        for (int h = PARTS / 2; h > 0; h /= 2)
            #pragma unroll
            for (int p = 0; p < h; p++) { v[p][0] += v[p + h][0]; v[p][1] += v[p + h][1]; }
        const float s = v[0][0] + v[0][1];
        float* o = y + (long long)m * ldy + n;
        *o = accum ? *o + s : s;
    }
}

// One row of activations: a warp a row of W, a lane a 32-block, no shared memory. A chain's blocks
// lie in 32 / N lanes, which hand its sum along in block order: the handing costs a few shuffles
// a step and lets every lane of the warp read the same row, so the launch runs at the memory's
// rate with few rows on their way when it ends. `b` is the block of the launch over `w`.
template <int F, int R = 1>
__device__ __forceinline__ void pq_line(const int b, const signed char* hi, const signed char* lo, const float2* meta,
    const PqW& w, float* y, int K, int N, int accum, int ldy = 0) {
    constexpr int C = PqChains<F>::N;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, turn = lane / C;
    const int n = b * (blockDim.x >> 5) + warp, nb = K >> 5;
    if (n >= N) return;
    const long long row = (long long)n * nb;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    PqB<F> cur, nxt;
    if (lane < nb) cur.fetch(w, row + lane);
    for (int at = lane; at - lane < nb; at += 32) {
        const bool on = at < nb;                       // K may end inside a step
        if (at + 32 < nb) nxt.fetch(w, row + at + 32); // the next block's bytes are on their way
        float t[R], c[R];
        float2 m[R];
        #pragma unroll
        for (int r = 0; r < R; r++) { t[r] = 0.f; c[r] = 0.f; m[r] = make_float2(0.f, 0.f); }
        if (on) {
            unsigned o[8]; float a0, a1, c0;
            cur.words(o);
            cur.scale(a0, a1, c0);
            // the weights are decoded once; each row of activations takes its own sum
            #pragma unroll
            for (int r = 0; r < R; r++) {
                const long long cell = (long long)r * nb + at;
                const uint4 h0 = __ldg((const uint4*)hi + 2 * cell), h1 = __ldg((const uint4*)hi + 2 * cell + 1);
                const uint4 l0 = __ldg((const uint4*)lo + 2 * cell), l1 = __ldg((const uint4*)lo + 2 * cell + 1);
                const float* f = pq_factors(meta, cell);
                m[r] = make_float2(__ldg(f), __ldg(f + 8));
                c[r] = c0;
                const unsigned xh[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
                const unsigned xl[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
                int sh[2] = {0, 0}, sl[2] = {0, 0};
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int p = PqB<F>::HALVES ? i >> 2 : 0;
                    sh[p] = __dp4a((int)o[i], (int)xh[i], sh[p]);
                    sl[p] = __dp4a((int)o[i], (int)xl[i], sl[p]);
                }
                t[r] = a0 * (float)(sh[0] * 256 + sl[0]);
                if (PqB<F>::HALVES) t[r] = fmaf(a1, (float)(sh[1] * 256 + sl[1]), t[r]);
            }
        }
        // before turn 0 lane l < C holds chain l; after the last turn it holds it again
        #pragma unroll
        for (int q = 0; q < 32 / C; q++) {
            #pragma unroll
            for (int r = 0; r < R; r++) {
                float s = fmaf(m[r].x, t[r], acc[r]);
                if (PqB<F>::OFFSET) s = fmaf(c[r], m[r].y, s);
                if (turn == q && on) acc[r] = s;
                acc[r] = __shfl_sync(0xffffffffu, acc[r], lane - C);     // taken modulo 32
            }
        }
        cur = nxt;
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        float a = acc[r];
        #pragma unroll
        for (int h = C / 2; h > 0; h >>= 1) a += __shfl_sync(0xffffffffu, a, lane + h);
        if (lane == 0) { float* o = y + (long long)r * ldy + n; *o = accum ? *o + a : a; }
    }
}

#define PQ_FEW_ARGS const signed char* hi, const signed char* lo, const float2* meta, \
    const unsigned char* nib, const unsigned char* ext, const unsigned char* hdr, const unsigned char* dd, \
    float* y, int K, int N, int M, int ldy, int accum
#define PQ_LINE(NAME, F) \
extern "C" __global__ void __launch_bounds__(64) NAME(PQ_FEW_ARGS) { \
    const PqW w = {nib, ext, hdr, dd}; \
    pq_line<F>(blockIdx.x, hi, lo, meta, w, y, K, N, accum); \
}
// two rows with the structure of one: the weights are read once, each row has its own chains
#define PQ_LINE_R(NAME, F, R) \
extern "C" __global__ void __launch_bounds__(64) NAME(PQ_FEW_ARGS) { \
    const PqW w = {nib, ext, hdr, dd}; \
    pq_line<F, R>(blockIdx.x, hi, lo, meta, w, y, K, N, accum, ldy); \
}
#define PQ_FEW(NAME, F) \
extern "C" __global__ void __launch_bounds__(256, 4) NAME(PQ_FEW_ARGS) { \
    __shared__ __align__(16) PqFewMem<F> sm; \
    const PqW w = {nib, ext, hdr, dd}; \
    pq_few<F>(sm, blockIdx.x, hi, lo, meta, w, y, K, N, M, ldy, accum); \
}
// twice the rows of W to a tile of X: half the reads of X, which at eight rows are as many as W's
#define PQ_FEW_WIDE(NAME, F) \
extern "C" __global__ void __launch_bounds__(512, 2) NAME(PQ_FEW_ARGS) { \
    __shared__ __align__(16) PqFewMem<F, 512> sm; \
    const PqW w = {nib, ext, hdr, dd}; \
    pq_few<F>(sm, blockIdx.x, hi, lo, meta, w, y, K, N, M, ldy, accum); \
}
#define PQ_FEW_AHEAD(NAME, F) \
extern "C" __global__ void __launch_bounds__(256, 4) NAME(PQ_FEW_ARGS) { \
    __shared__ __align__(16) PqFewMem<F> sm; \
    const PqW w = {nib, ext, hdr, dd}; \
    pq_few<F, 3>(sm, blockIdx.x, hi, lo, meta, w, y, K, N, M, ldy, accum); \
}
PQ_FEW_AHEAD(pq_few_ahead_q4k, PQ_4K)
PQ_FEW_AHEAD(pq_few_ahead_iq4xs, PQ_XS)
PQ_FEW_AHEAD(pq_few_ahead_iq4nl, PQ_NL)
#define PQ_FEW_ALL(T, F) PQ_LINE(pq_line_##T, F) PQ_LINE_R(pq_line2_##T, F, 2) PQ_FEW(pq_few_##T, F)
PQ_FEW_ALL(q4k, PQ_4K)
PQ_FEW_ALL(q5k, PQ_5K)
PQ_FEW_ALL(q6k, PQ_6K)
PQ_FEW_ALL(iq4xs, PQ_XS)
PQ_FEW_ALL(iq4nl, PQ_NL)
PQ_FEW_ALL(q80, PQ_80)
// with 8 chains the wide tile gains nothing
PQ_FEW_WIDE(pq_few_wide_q5k, PQ_5K)
PQ_FEW_WIDE(pq_few_wide_q6k, PQ_6K)
PQ_FEW_WIDE(pq_few_wide_q80, PQ_80)

// Up to three groups of columns of one weight, each in its own format, in one launch: the blocks
// of the first group, then the second's, then the third's. A small group so runs beside a large
// one instead of alone on the card. `f` is PQ_*, `c` the group's first column of y, `n` its columns.
#define PQ_GROUP_ARGS const signed char* hi, const signed char* lo, const float2* meta, float* y, \
    const unsigned char* nib0, const unsigned char* ext0, const unsigned char* hdr0, const unsigned char* dd0, \
    const unsigned char* nib1, const unsigned char* ext1, const unsigned char* hdr1, const unsigned char* dd1, \
    const unsigned char* nib2, const unsigned char* ext2, const unsigned char* hdr2, const unsigned char* dd2, \
    int K, int M, int ldy, int accum, int f0, int c0, int n0, int f1, int c1, int n1, int f2, int c2, int n2
// the launch's block as block `b` of its group; ROWS(f) rows of format f a block
#define PQ_GROUP_FIND(ROWS) \
    int b = blockIdx.x, f = f0, c = c0, n = n0; \
    PqW w = {nib0, ext0, hdr0, dd0}; \
    const int b0 = (n0 + ROWS(f0) - 1) / ROWS(f0), b1 = (n1 + ROWS(f1) - 1) / ROWS(f1); \
    if (b >= b0 + b1) { b -= b0 + b1; f = f2; c = c2; n = n2; w = {nib2, ext2, hdr2, dd2}; } \
    else if (b >= b0) { b -= b0; f = f1; c = c1; n = n1; w = {nib1, ext1, hdr1, dd1}; } \
    y += c;
#define PQ_EACH(DO) switch (f) { DO(PQ_4K) DO(PQ_5K) DO(PQ_6K) DO(PQ_XS) DO(PQ_NL) DO(PQ_80) }

#define PQ_FEW_ROWS(f) (T / ((f) == PQ_4K || (f) == PQ_XS || (f) == PQ_NL ? PqChains<PQ_4K>::N : PqChains<PQ_80>::N))
#define PQ_FEW_GROUP(F) case F: pq_few<F>(*(PqFewMem<F, T>*)&mem, b, hi, lo, meta, w, y, K, n, M, ldy, accum); break;
#define PQ_FEW_GROUPS(NAME, THREADS, PER) \
extern "C" __global__ void __launch_bounds__(THREADS, PER) NAME(PQ_GROUP_ARGS) { \
    constexpr int T = THREADS; \
    /* the formats' tiles are never live together */ \
    __shared__ __align__(16) union { \
        char a[sizeof(PqFewMem<PQ_4K, T>)], b[sizeof(PqFewMem<PQ_80, T>)]; \
    } mem; \
    PQ_GROUP_FIND(PQ_FEW_ROWS) \
    PQ_EACH(PQ_FEW_GROUP) \
}
PQ_FEW_GROUPS(pq_few_groups, 256, 4)
PQ_FEW_GROUPS(pq_few_groups_wide, 512, 2)

// M and ldy are unused: one row
#define PQ_LINE_ROWS(f) ((int)blockDim.x >> 5)
#define PQ_LINE_GROUP(F) case F: pq_line<F>(b, hi, lo, meta, w, y, K, n, accum); break;
extern "C" __global__ void __launch_bounds__(64) pq_line_groups(PQ_GROUP_ARGS) {
    PQ_GROUP_FIND(PQ_LINE_ROWS)
    PQ_EACH(PQ_LINE_GROUP)
}
// two rows: the same, a row of `y` every `ldy`
#define PQ_LINE_GROUP_R(F, R) case F: pq_line<F, R>(b, hi, lo, meta, w, y, K, n, accum, ldy); break;
#define PQ_LINE_GROUPS_R(NAME, R) \
extern "C" __global__ void __launch_bounds__(64) NAME(PQ_GROUP_ARGS) { \
    PQ_GROUP_FIND(PQ_LINE_ROWS) \
    switch (f) { PQ_LINE_GROUP_R(PQ_4K, R) PQ_LINE_GROUP_R(PQ_5K, R) PQ_LINE_GROUP_R(PQ_6K, R) PQ_LINE_GROUP_R(PQ_XS, R) PQ_LINE_GROUP_R(PQ_NL, R) PQ_LINE_GROUP_R(PQ_80, R) } \
}
PQ_LINE_GROUPS_R(pq_line2_groups, 2)
"#;

macro_rules! names {
    ($($t:literal),*) => { &[$(concat!("pq_line_", $t), concat!("pq_line2_", $t), concat!("pq_few_", $t)),*, "pq_few_groups", "pq_few_groups_wide", "pq_line_groups",
        "pq_line2_groups",
        "pq_few_wide_q5k", "pq_few_wide_q6k", "pq_few_wide_q80", "pq_few_ahead_q4k", "pq_few_ahead_iq4xs", "pq_few_ahead_iq4nl"] };
}
pub const NAMES: &[&str] = names!("q4k", "q5k", "q6k", "iq4xs", "iq4nl", "q80");
