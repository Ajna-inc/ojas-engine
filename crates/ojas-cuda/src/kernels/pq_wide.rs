//! Nine to sixteen rows of activations through a planar block-quantised weight in one pass over it:
//! the matmuls of a verify of a long draft. The bits are those of `pq_few` (the same integer block
//! sums added in the same `PqChains` order), so a row still gives what a one-row step gives; the
//! tensor cores do two products where `pq_few` does one.
//!
//! Entries `pq_wide16_<fmt>` and `pq_wide16_groups`, with the arguments of `pq_few_<fmt>` and
//! `pq_few_groups`, in blocks of 512 threads that take 256 / chains rows of W. `K % 256 == 0`.
//! To retune for a card: the threads of a block (`T`, with `threads` and `per` of `pq::WIDE16`) and
//! the products a warp shares an X tile between (`CG`: eight columns each).

/// The block decoders of `pq`, which this family shares.
pub use super::pq_few::decoders;

pub const BODY: &str = r#"
template <int F> struct PqChains { static constexpr int N = (F == PQ_4K || F == PQ_XS || F == PQ_NL) ? 8 : 16; };

// The shared memory of a block: tiles of W and X, then their factors.
// `T` threads take NR rows of W by 8 * CG rows of X. A warp multiplies 16 rows of W by CW of their
// chains: two by eight rows of X, one by sixteen, so that a thread's eight sums and the bytes on
// their way to it fit in the 64 registers that 1024 threads leave each other.
template <int F, int CG, int T, int CW = 2 / CG> struct PqWideMem {
    static constexpr int NB = PqChains<F>::N, NR = T * CW / (2 * NB), ST = NB * 8 + 4;
    unsigned W[NR * ST], X[2][8 * CG * ST];
    float2 Ws[NB][NR], Xs[NB][8 * CG];
};

// Block `blk` of the launch over the weight `w`.
template <int F, int CG, int T, int CW, bool EP = false>
__device__ __forceinline__ void pq_wide(PqWideMem<F, CG, T, CW>& sm, const int blk, const signed char* hi, const signed char* lo, const float2* meta,
    const PqW& w, float* y, int K, int N, int M, int ldy, int accum, const int parts = 1) {
    // a step: NR rows of W, NB 32-blocks of each, a thread fetches at most one. PARTS warps share a row.
    constexpr int NB = PqChains<F>::N, NR = PqWideMem<F, CG, T, CW>::NR, KS = NB * 32, RG = NR / 16, PARTS = NB / CW, WST = PqWideMem<F, CG, T, CW>::ST, XST = WST;
    constexpr int XR = T / (2 * NB), SETS = 8 * CG > XR ? 8 * CG / XR : 1;   // rows of X the threads take, and how often
    auto& sW = sm.W; auto& sX = sm.X; auto& sWs = sm.Ws; auto& sXs = sm.Xs;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, j2 = 2 * (lane & 3);
    const int n0 = blk * NR, nb = K >> 5;
    // of the K columns this launch's block sums those from k0 on: rows stay `row` and `nb * parts` blocks apart
    const int nw = parts == 1 ? nb : nb * parts, row = parts == 1 ? K : K * parts;
    const int rg = (warp % RG) * 16, part = warp / RG;
    // the thread's block of W, and of X: 16 bytes of one plane
    const int wr = tid / NB, wb = tid % NB;
    const int xm = (tid >> 1) / (NB), xb = (tid >> 1) % NB, xp = tid & 1;
    PqB<F> wf;
    uint4 xh[SETS], xl[SETS]; float2 mf[SETS];
    // a thread takes one block's half of both planes of X, of SETS rows
    auto fetch = [&](int k) {
        // K may end inside a step: the blocks past it multiply zeros
        if (wr < NR) wf.fetch(w, (long long)min(n0 + wr, N - 1) * nw + min((k >> 5) + wb, nb - 1));
        #pragma unroll
        for (int s = 0; s < SETS; s++) {
            const int m = xm + XR * s;
            if (m < M && (k >> 5) + xb < nb) {
                const long long at = (long long)m * row + k + 32 * xb + 16 * xp;
                xh[s] = __ldg((const uint4*)(hi + at)); xl[s] = __ldg((const uint4*)(lo + at));
                if (xp == 0) { const float* f = pq_factors(meta, (long long)m * nw + (k >> 5) + xb); mf[s] = make_float2(__ldg(f), __ldg(f + 8)); }
            } else {
                xh[s] = xl[s] = make_uint4(0u, 0u, 0u, 0u); mf[s] = make_float2(0.f, 0.f);
            }
        }
    };
    auto put = [&]() {
        if (wr < NR) {
            unsigned o[8]; float a0, a1, c;
            wf.words(o);
            wf.scale(a0, a1, c);
            uint4* d = (uint4*)(sW + wr * WST + 8 * wb);
            d[0] = make_uint4(o[0], o[1], o[2], o[3]);
            d[1] = make_uint4(o[4], o[5], o[6], o[7]);
            sWs[wb][wr] = make_float2(a0, PqB<F>::HALVES ? a1 : c);
        }
        #pragma unroll
        for (int s = 0; s < SETS; s++) {
            const int m = xm + XR * s;
            if (m >= 8 * CG) continue;
            *(uint4*)(sX[0] + m * XST + 8 * xb + 4 * xp) = xh[s];
            *(uint4*)(sX[1] + m * XST + 8 * xb + 4 * xp) = xl[s];
            if (xp == 0) sXs[xb][m] = mf[s];
        }
    };
    float acc[CW][4 * CG];                             // of the chains from CW * part on
    #pragma unroll
    for (int a = 0; a < CW; a++)
        #pragma unroll
        for (int c = 0; c < 4 * CG; c++) acc[a][c] = 0.f;
    auto compute = [&]() {
        #pragma unroll
        for (int i = 0; i < CW; i++) {
            const int bk = part * CW + i;
            unsigned a[4];
            const unsigned* ap = sW + (rg + (lane & 15)) * WST + bk * 8 + (lane >> 4) * 4;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"((unsigned)__cvta_generic_to_shared(ap)));
            const float2 ws[2] = {sWs[bk][rg + g], sWs[bk][rg + 8 + g]};
            #pragma unroll
            for (int cg = 0; cg < CG; cg++) {              // eight columns of X at a time
                unsigned b[4];
                const unsigned* bp = sX[lane >> 4] + ((lane & 7) + 8 * cg) * XST + bk * 8 + ((lane >> 3) & 1) * 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"((unsigned)__cvta_generic_to_shared(bp)));
                const float4 xs = *(const float4*)&sXs[bk][8 * cg + j2];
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
                    acc[i][4 * cg + c] = fmaf(t, (c & 1) ? xs.z : xs.x, acc[i][4 * cg + c]);
                    if (PqB<F>::OFFSET) acc[i][4 * cg + c] = fmaf(s.y, (c & 1) ? xs.w : xs.y, acc[i][4 * cg + c]);
                }
            }
        }
    };
    fetch(0);
    for (int k = 0; k < K; k += KS) {
        put();
        __syncthreads();
        if (k + KS < K) fetch(k + KS);
        compute();
        __syncthreads();
    }
    if (EP) {
        // every thread folds an output: all the columns of the tile are written first (the chains in rows of NR + 1, so that the reads of
        // a warp, consecutive rows of W, meet no bank twice), the same fold of the chains as below
        constexpr int NRP = NR + 1, MW = 8 * CG;
        float* sp = (float*)&sm;
        #pragma unroll
        for (int cg = 0; cg < CG; cg++)
            #pragma unroll
            for (int i = 0; i < CW; i++)
                #pragma unroll
                for (int c = 0; c < 4; c++)
                    sp[((part * CW + i) * MW + 8 * cg + j2 + (c & 1)) * NRP + rg + (c >> 1) * 8 + g] = acc[i][4 * cg + c];
        __syncthreads();
        for (int o = tid; o < NR * MW; o += T) {
            const int r = o % NR, m = o / NR, n = n0 + r;
            if (m >= M || n >= N) continue;
            float v[NB];
            #pragma unroll
            for (int p = 0; p < NB; p++) v[p] = sp[(p * MW + m) * NRP + r];
            #pragma unroll
            for (int h = NB / 2; h > 0; h /= 2)
                #pragma unroll
                for (int p = 0; p < h; p++) v[p] += v[p + h];
            float* o2 = y + (long long)m * ldy + n;
            *o2 = accum ? *o2 + v[0] : v[0];
        }
        return;
    }
    // the chains of a row meet in shared memory, over the tiles, eight columns at a time
    float* sp = (float*)&sm;
    #pragma unroll
    for (int cg = 0; cg < CG; cg++) {
        #pragma unroll
        for (int i = 0; i < CW; i++)
            #pragma unroll
            for (int c = 0; c < 4; c++)
                sp[(((part * CW + i) * NR + rg + (c >> 1) * 8 + g) * 8) + j2 + (c & 1)] = acc[i][4 * cg + c];
        __syncthreads();
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            const int r = rg + (c >> 1) * 8 + g, at = j2 + (c & 1), m = 8 * cg + at, n = n0 + r;
            if (part || m >= M || n >= N) continue;
            // chain h meets chain h + half
            float v[NB];
            #pragma unroll
            for (int p = 0; p < NB; p++) v[p] = sp[(p * NR + r) * 8 + at];
            #pragma unroll
            for (int h = NB / 2; h > 0; h /= 2)
                #pragma unroll
                for (int p = 0; p < h; p++) v[p] += v[p + h];
            float* o = y + (long long)m * ldy + n;
            *o = accum ? *o + v[0] : v[0];
        }
        if (cg + 1 < CG) __syncthreads();
    }
}

#define PQ_FEW_ARGS const signed char* hi, const signed char* lo, const float2* meta, \
    const unsigned char* nib, const unsigned char* ext, const unsigned char* hdr, const unsigned char* dd, \
    float* y, int K, int N, int M, int ldy, int accum
#define PQ_WIDE(NAME, F, CG, T) \
extern "C" __global__ void __launch_bounds__(T, 1024 / T) NAME(PQ_FEW_ARGS) { \
    __shared__ __align__(16) PqWideMem<F, CG, T> sm; \
    const PqW w = {nib, ext, hdr, dd}; \
    pq_wide<F, CG, T>(sm, blockIdx.x, hi, lo, meta, w, y, K, N, M, ldy, accum); \
}
PQ_WIDE(pq_wide16_q4k, PQ_4K, 2, 512)
PQ_WIDE(pq_wide16_q5k, PQ_5K, 2, 512)
PQ_WIDE(pq_wide16_q6k, PQ_6K, 2, 512)
PQ_WIDE(pq_wide16_iq4xs, PQ_XS, 2, 512)
PQ_WIDE(pq_wide16_iq4nl, PQ_NL, 2, 512)
PQ_WIDE(pq_wide16_q80, PQ_80, 2, 512)
// The columns of W in blockIdx.y parts, each 256 or a multiple of it: y[z * M + m][n] is part z's
// sum, for a reader that adds them. More blocks where N is too short to fill the card.
#define PQ_WIDE_PARTS(NAME, F) \
extern "C" __global__ void __launch_bounds__(512, 2) NAME(PQ_FEW_ARGS) { \
    __shared__ __align__(16) PqWideMem<F, 2, 512> sm; \
    const int z = blockIdx.y, parts = gridDim.y, k = K / parts; \
    const long long b = (long long)z * (k >> 5), s = b >> 3; \
    const PqW w = {nib + b * (F == PQ_80 ? 32 : 16), ext + b * (F == PQ_6K ? 8 : 4), \
                   hdr + (F == PQ_4K || F == PQ_5K ? s * 16 : F == PQ_XS ? s * 8 : b * 2), dd + s * 2}; \
    pq_wide<F, 2, 512>(sm, blockIdx.x, hi + z * k, lo + z * k, (const float2*)pq_factors(meta, b), w, y + (long long)z * M * ldy, k, N, M, ldy, 0, parts); \
}
PQ_WIDE_PARTS(pq_wide16_parts_q4k, PQ_4K)
PQ_WIDE_PARTS(pq_wide16_parts_q5k, PQ_5K)
PQ_WIDE_PARTS(pq_wide16_parts_q6k, PQ_6K)
PQ_WIDE_PARTS(pq_wide16_parts_iq4xs, PQ_XS)
PQ_WIDE_PARTS(pq_wide16_parts_iq4nl, PQ_NL)
PQ_WIDE_PARTS(pq_wide16_parts_q80, PQ_80)
PQ_WIDE(pq_wide16l_q4k, PQ_4K, 2, 1024)
PQ_WIDE(pq_wide16l_q5k, PQ_5K, 2, 1024)
PQ_WIDE(pq_wide16l_q6k, PQ_6K, 2, 1024)
PQ_WIDE(pq_wide16l_iq4xs, PQ_XS, 2, 1024)
PQ_WIDE(pq_wide16l_iq4nl, PQ_NL, 2, 1024)
PQ_WIDE(pq_wide16l_q80, PQ_80, 2, 1024)


// Up to three groups of columns of one weight, each in its own format, in one launch: the blocks
// of the first group, then the second's, then the third's. As `pq_few_groups`. `f` is PQ_*, `c` the group's first column of y, `n` its columns.
// The formats' tiles are never live together.
#define PQ_GROUP(F) case F: pq_wide<F, 2, BLOCK>(*(PqWideMem<F, 2, BLOCK>*)&mem, b, hi, lo, meta, w, y, K, n, M, ldy, accum); break;
#define PQ_WIDE_GROUPS(NAME, T) \
extern "C" __global__ void __launch_bounds__(T, 1024 / T) NAME( \
    const signed char* hi, const signed char* lo, const float2* meta, float* y, \
    const unsigned char* nib0, const unsigned char* ext0, const unsigned char* hdr0, const unsigned char* dd0, \
    const unsigned char* nib1, const unsigned char* ext1, const unsigned char* hdr1, const unsigned char* dd1, \
    const unsigned char* nib2, const unsigned char* ext2, const unsigned char* hdr2, const unsigned char* dd2, \
    int K, int M, int ldy, int accum, int f0, int c0, int n0, int f1, int c1, int n1, int f2, int c2, int n2) { \
    constexpr int BLOCK = T; \
    __shared__ __align__(16) union { \
        char a[sizeof(PqWideMem<PQ_4K, 2, T>)], b[sizeof(PqWideMem<PQ_80, 2, T>)]; \
    } mem; \
    auto blocks = [](int f, int n) { \
        const int nr = (f == PQ_4K || f == PQ_XS || f == PQ_NL) ? PqWideMem<PQ_4K, 2, T>::NR : PqWideMem<PQ_80, 2, T>::NR; \
        return (n + nr - 1) / nr; \
    }; \
    int b = blockIdx.x, f = f0, c = c0, n = n0; \
    PqW w = {nib0, ext0, hdr0, dd0}; \
    const int b0 = blocks(f0, n0), b1 = blocks(f1, n1); \
    if (b >= b0 + b1) { b -= b0 + b1; f = f2; c = c2; n = n2; w = {nib2, ext2, hdr2, dd2}; } \
    else if (b >= b0) { b -= b0; f = f1; c = c1; n = n1; w = {nib1, ext1, hdr1, dd1}; } \
    y += c; \
    switch (f) { PQ_GROUP(PQ_4K) PQ_GROUP(PQ_5K) PQ_GROUP(PQ_6K) PQ_GROUP(PQ_XS) PQ_GROUP(PQ_NL) PQ_GROUP(PQ_80) } \
}
PQ_WIDE_GROUPS(pq_wide16_groups, 512)
PQ_WIDE_GROUPS(pq_wide16l_groups, 1024)

// Twice the rows of weights again, 128, for the formats of eight chains: a warp has two chains of
// its rows. The tiles need more than a kernel may have statically: pq_wide::TALL_BYTES at launch.
#define PQ_TALL_BYTES 53248
#define PQ_Y2_BYTES 40960
#define PQ_Y4_BYTES 67584
extern __shared__ __align__(16) char pq_tall_mem[];
template <int F> struct PqTall { static constexpr int CW = PqChains<F>::N == 8 ? 2 : 1; typedef PqWideMem<F, 2, 1024, CW> Mem; };
#define PQ_TALL_RUN(F, B, N) pq_wide<F, 2, 1024, PqTall<F>::CW>(*(PqTall<F>::Mem*)pq_tall_mem, B, hi, lo, meta, w, y, K, N, M, ldy, accum)
#define PQ_TALL(NAME, F) \
extern "C" __global__ void __launch_bounds__(1024, 1) NAME(PQ_FEW_ARGS) { \
    const PqW w = {nib, ext, hdr, dd}; \
    PQ_TALL_RUN(F, blockIdx.x, N); \
}
PQ_TALL(pq_tall16_q4k, PQ_4K)
PQ_TALL(pq_tall16_iq4xs, PQ_XS)
PQ_TALL(pq_tall16_iq4nl, PQ_NL)
// as pq_wide16l_groups; formats of sixteen chains keep its tiles
extern "C" __global__ void __launch_bounds__(1024, 1) pq_tall16_groups(
    const signed char* hi, const signed char* lo, const float2* meta, float* y,
    const unsigned char* nib0, const unsigned char* ext0, const unsigned char* hdr0, const unsigned char* dd0,
    const unsigned char* nib1, const unsigned char* ext1, const unsigned char* hdr1, const unsigned char* dd1,
    const unsigned char* nib2, const unsigned char* ext2, const unsigned char* hdr2, const unsigned char* dd2,
    int K, int M, int ldy, int accum, int f0, int c0, int n0, int f1, int c1, int n1, int f2, int c2, int n2) {
    auto blocks = [](int f, int n) {
        const int nr = (f == PQ_4K || f == PQ_XS || f == PQ_NL) ? PqTall<PQ_4K>::Mem::NR : PqTall<PQ_80>::Mem::NR;
        return (n + nr - 1) / nr;
    };
    int b = blockIdx.x, f = f0, c = c0, n = n0;
    PqW w = {nib0, ext0, hdr0, dd0};
    const int b0 = blocks(f0, n0), b1 = blocks(f1, n1);
    if (b >= b0 + b1) { b -= b0 + b1; f = f2; c = c2; n = n2; w = {nib2, ext2, hdr2, dd2}; }
    else if (b >= b0) { b -= b0; f = f1; c = c1; n = n1; w = {nib1, ext1, hdr1, dd1}; }
    y += c;
    #define PQ_TALL_GROUP(F) case F: PQ_TALL_RUN(F, b, n); break;
    switch (f) { PQ_TALL_GROUP(PQ_4K) PQ_TALL_GROUP(PQ_5K) PQ_TALL_GROUP(PQ_6K) PQ_TALL_GROUP(PQ_XS) PQ_TALL_GROUP(PQ_NL) PQ_TALL_GROUP(PQ_80) }
}
// Many rows with the arithmetic of sixteen: one block takes the rows of W of `pq_wide16l_*` for 8 * CG rows of X (CG 2: sixteen, 4: 32). The
// blocks are numbered with the groups fastest, so the blocks that run together read the same rows of W (from the L2, after the first). A row's
// sums do not depend on its neighbours, so the bits are those of a launch of 16 rows (or of one) for every row. The rows of y are `ldy` apart.
// The tiles and the meeting of the chains are in dynamic shared memory of PQ_Y2_BYTES (CG 2), PQ_Y4_BYTES (CG 4).
#define PQ_WIDE_YD(NAME, F, CG) \
extern "C" __global__ void __launch_bounds__(1024, 1) NAME(PQ_FEW_ARGS) { \
    typedef PqWideMem<F, CG, 1024, 1> Mem; \
    const PqW w = {nib, ext, hdr, dd}; \
    constexpr int MX = 8 * CG; \
    const int groups = (M + MX - 1) / MX, gy = blockIdx.x % groups, bx = blockIdx.x / groups, r0 = gy * MX; \
    pq_wide<F, CG, 1024, 1, true>(*(Mem*)pq_tall_mem, bx, hi + (long long)r0 * K, lo + (long long)r0 * K, meta + (long long)r0 * (K >> 5), w, y + (long long)r0 * ldy, K, N, min(MX, M - r0), ldy, accum); \
}
#define PQ_WIDE_YD_ALL(CG, S) \
PQ_WIDE_YD(pq_widey##S##_q4k, PQ_4K, CG) PQ_WIDE_YD(pq_widey##S##_q5k, PQ_5K, CG) PQ_WIDE_YD(pq_widey##S##_q6k, PQ_6K, CG) \
PQ_WIDE_YD(pq_widey##S##_iq4xs, PQ_XS, CG) PQ_WIDE_YD(pq_widey##S##_iq4nl, PQ_NL, CG) PQ_WIDE_YD(pq_widey##S##_q80, PQ_80, CG)
PQ_WIDE_YD_ALL(2, 2)
PQ_WIDE_YD_ALL(4, 4)
#define PQ_Y_FITS(F, CG, BYTES) (sizeof(PqWideMem<F, CG, 1024, 1>) <= BYTES && PqChains<F>::N * 8 * CG * (PqWideMem<F, CG, 1024, 1>::NR + 1) * 4 <= BYTES)
static_assert(PQ_Y_FITS(PQ_80, 2, PQ_Y2_BYTES) && PQ_Y_FITS(PQ_4K, 2, PQ_Y2_BYTES), "Y2_BYTES is too small");
static_assert(PQ_Y_FITS(PQ_80, 4, PQ_Y4_BYTES) && PQ_Y_FITS(PQ_4K, 4, PQ_Y4_BYTES), "Y4_BYTES is too small");
static_assert(sizeof(PqTall<PQ_4K>::Mem) <= PQ_TALL_BYTES && sizeof(PqTall<PQ_80>::Mem) <= PQ_TALL_BYTES, "TALL_BYTES is too small");
"#;

/// Shared memory a block of the `pq_tall16` kernels is launched with; `PQ_TALL_BYTES` in the text.
pub const TALL_BYTES: u32 = 53248;

/// Shared memory a block of `pq_widey2_*` / `pq_widey4_*` is launched with (`PQ_Y2_BYTES`, `PQ_Y4_BYTES`).
pub const Y_BYTES: [u32; 2] = [40960, 67584];

pub const NAMES: &[&str] = &[
    "pq_wide16_q4k", "pq_wide16_q5k", "pq_wide16_q6k", "pq_wide16_iq4xs", "pq_wide16_iq4nl", "pq_wide16_q80", "pq_wide16_groups",
    "pq_wide16l_q4k", "pq_wide16l_q5k", "pq_wide16l_q6k", "pq_wide16l_iq4xs", "pq_wide16l_iq4nl", "pq_wide16l_q80", "pq_wide16l_groups",
    "pq_widey2_q4k", "pq_widey2_q5k", "pq_widey2_q6k", "pq_widey2_iq4xs", "pq_widey2_iq4nl", "pq_widey2_q80", "pq_widey4_q4k", "pq_widey4_q5k", "pq_widey4_q6k", "pq_widey4_iq4xs", "pq_widey4_iq4nl", "pq_widey4_q80",
    "pq_wide16_parts_q4k", "pq_wide16_parts_q5k", "pq_wide16_parts_q6k", "pq_wide16_parts_iq4xs", "pq_wide16_parts_iq4nl", "pq_wide16_parts_q80",
    "pq_tall16_q4k", "pq_tall16_iq4xs", "pq_tall16_iq4nl", "pq_tall16_groups",
];
