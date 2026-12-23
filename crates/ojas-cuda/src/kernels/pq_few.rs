//! One to eight rows of activations through a planar block-quantised weight (`crate::pq`): the
//! matmuls of decode steps, draft steps and batched verifies.
//!
//! * `pq_line` takes one row with the int8 dot product, a lane to each 32-block: no shared memory
//!   and no barriers.
//! * `pq_few` takes the int8 tensor cores. A product costs the same for one column as for eight
//!   and the weights are read once, so a launch takes about the same time at any row count.
//!
//! Activations are those of `pq_gemv*`: 16 bits, `x = s * (256 * hi + lo)`, an exact integer sum
//! per 32-block. A row's result has the same bits in every form and at every row count: the
//! scaled block sums are added in the same `PqChains` order everywhere. So a batched verify
//! computes exactly what one-row steps compute.
//!
//! | entry               | buffers                              | scalars              | launch |
//! |---------------------|--------------------------------------|----------------------|--------|
//! | `pq_line_<fmt>`     | hi, lo, meta, nib, ext, hdr, dd, y   | K, N, M, ldy, accum  | `[ceil(N / (256 / chains))]`, 256 |
//! | `pq_few_<fmt>`      | the same                             | the same             | the same |
//!
//! | `pq_few_groups`     | hi, lo, meta, y, 3 x (nib, ext, hdr, dd) | K, M, ldy, accum, 3 x (format, column, columns) | the groups' blocks together, 256 |
//!
//! `K % 256 == 0`; `M <= 8`, 1 for `pq_line`.

/// The block decoders of `pq`, which this family shares.
pub fn decoders() -> &'static str {
    super::pq::BODY.split("// ---- activation quantisers").next().expect("the decoders come first")
}

pub const BODY: &str = r#"
// A row of W is summed in PQ_CHAINS chains, block b in chain b % PQ_CHAINS, and the chains fold
// in halves. Both forms below do exactly that, so they give the same bits.
template <int F> struct PqChains { static constexpr int N = (F == PQ_4K || F == PQ_XS || F == PQ_NL) ? 8 : 16; };

// The shared memory of a pq_few block: tiles of W and X, then their factors.
template <int F> struct PqFewMem {
    static constexpr int NB = PqChains<F>::N, NR = 256 / NB, ST = NB * 8 + 4;
    unsigned W[NR * ST], X[2][8 * ST];
    float2 Ws[NB][NR], Xs[NB][8];
};

// Block `blk` of the launch over the weight `w`.
template <int F>
__device__ __forceinline__ void pq_few(PqFewMem<F>& sm, const int blk, const signed char* hi, const signed char* lo, const float2* meta,
    const PqW& w, float* y, int K, int N, int M, int ldy, int accum) {
    // a step: NR rows of W, NB 32-blocks of each, one block a thread. A warp multiplies 16 rows by
    // two of the blocks; PARTS warps share a row.
    constexpr int NB = PqChains<F>::N, NR = 256 / NB, KS = NB * 32, RG = NR / 16, PARTS = NB / 2, WST = PqFewMem<F>::ST, XST = WST;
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
    auto fetch = [&](int k) {
        // K may end inside a step: the blocks past it multiply zeros
        wf.fetch(w, (long long)min(n0 + wr, N - 1) * nb + min((k >> 5) + wb, nb - 1));
        if (xm < M && (k >> 5) + xb < nb) {
            const long long at = (long long)xm * K + k + 32 * xb + 16 * xp;
            xh = __ldg((const uint4*)(hi + at)); xl = __ldg((const uint4*)(lo + at));
            if (xp == 0) mf = __ldg(meta + (long long)xm * nb + (k >> 5) + xb);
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

// One row of activations without shared memory: a warp takes 32 / N rows of W, N lanes to each. The lanes of
// a group read the same activations, so the first-level cache serves them once.
template <int F>
__device__ __forceinline__ void pq_line(const signed char* hi, const signed char* lo, const float2* meta,
    const PqW& w, float* y, int K, int N, int accum) {
    constexpr int L = PqChains<F>::N;
    const int tid = threadIdx.x, sub = tid % L, n = blockIdx.x * (blockDim.x / L) + tid / L, nb = K >> 5;
    const long long row = (long long)min(n, N - 1) * nb;
    float acc = 0.f;
    PqB<F> cur, nxt;
    cur.fetch(w, row + sub);
    for (int b = sub; b < nb; b += L) {
        if (b + L < nb) nxt.fetch(w, row + b + L);     // the next block's bytes are on their way
        unsigned o[8]; float a0, a1, c;
        cur.words(o);
        cur.scale(a0, a1, c);
        const uint4 h0 = __ldg((const uint4*)hi + 2 * b), h1 = __ldg((const uint4*)hi + 2 * b + 1);
        const uint4 l0 = __ldg((const uint4*)lo + 2 * b), l1 = __ldg((const uint4*)lo + 2 * b + 1);
        const float2 m = __ldg(meta + b);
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
        acc = fmaf(m.x, t, acc);
        if (PqB<F>::OFFSET) acc = fmaf(c, m.y, acc);
        cur = nxt;
    }
    #pragma unroll
    for (int h = L / 2; h > 0; h >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, h);
    if (sub == 0 && n < N) y[n] = accum ? y[n] + acc : acc;
}

#define PQ_FEW_ARGS const signed char* hi, const signed char* lo, const float2* meta, \
    const unsigned char* nib, const unsigned char* ext, const unsigned char* hdr, const unsigned char* dd, \
    float* y, int K, int N, int M, int ldy, int accum
#define PQ_LINE(NAME, F) \
extern "C" __global__ void __launch_bounds__(256) NAME(PQ_FEW_ARGS) { \
    const PqW w = {nib, ext, hdr, dd}; \
    pq_line<F>(hi, lo, meta, w, y, K, N, accum); \
}
#define PQ_FEW(NAME, F) \
extern "C" __global__ void __launch_bounds__(256, 4) NAME(PQ_FEW_ARGS) { \
    __shared__ __align__(16) PqFewMem<F> sm; \
    const PqW w = {nib, ext, hdr, dd}; \
    pq_few<F>(sm, blockIdx.x, hi, lo, meta, w, y, K, N, M, ldy, accum); \
}
#define PQ_FEW_ALL(T, F) PQ_LINE(pq_line_##T, F) PQ_FEW(pq_few_##T, F)
PQ_FEW_ALL(q4k, PQ_4K)
PQ_FEW_ALL(q5k, PQ_5K)
PQ_FEW_ALL(q6k, PQ_6K)
PQ_FEW_ALL(iq4xs, PQ_XS)
PQ_FEW_ALL(iq4nl, PQ_NL)
PQ_FEW_ALL(q80, PQ_80)

// Up to three groups of columns of one weight, each in its own format, in one launch: the blocks
// of the first group, then the second's, then the third's. A small group so runs beside a large
// one instead of alone on the card. `f` is PQ_*, `c` the group's first column of y, `n` its columns.
extern "C" __global__ void __launch_bounds__(256, 4) pq_few_groups(
    const signed char* hi, const signed char* lo, const float2* meta, float* y,
    const unsigned char* nib0, const unsigned char* ext0, const unsigned char* hdr0, const unsigned char* dd0,
    const unsigned char* nib1, const unsigned char* ext1, const unsigned char* hdr1, const unsigned char* dd1,
    const unsigned char* nib2, const unsigned char* ext2, const unsigned char* hdr2, const unsigned char* dd2,
    int K, int M, int ldy, int accum, int f0, int c0, int n0, int f1, int c1, int n1, int f2, int c2, int n2) {
    // the formats' tiles are never live together
    __shared__ __align__(16) union {
        char a[sizeof(PqFewMem<PQ_4K>)], b[sizeof(PqFewMem<PQ_80>)];
    } mem;
    auto blocks = [](int f, int n) {
        const int nr = (f == PQ_4K || f == PQ_XS || f == PQ_NL) ? 256 / PqChains<PQ_4K>::N : 256 / PqChains<PQ_80>::N;
        return (n + nr - 1) / nr;
    };
    int b = blockIdx.x, f = f0, c = c0, n = n0;
    PqW w = {nib0, ext0, hdr0, dd0};
    const int b0 = blocks(f0, n0), b1 = blocks(f1, n1);
    if (b >= b0 + b1) { b -= b0 + b1; f = f2; c = c2; n = n2; w = {nib2, ext2, hdr2, dd2}; }
    else if (b >= b0) { b -= b0; f = f1; c = c1; n = n1; w = {nib1, ext1, hdr1, dd1}; }
    y += c;
#define PQ_GROUP(F) case F: pq_few<F>(*(PqFewMem<F>*)&mem, b, hi, lo, meta, w, y, K, n, M, ldy, accum); break;
    switch (f) { PQ_GROUP(PQ_4K) PQ_GROUP(PQ_5K) PQ_GROUP(PQ_6K) PQ_GROUP(PQ_XS) PQ_GROUP(PQ_NL) PQ_GROUP(PQ_80) }
}
"#;

macro_rules! names {
    ($($t:literal),*) => { &[$(concat!("pq_line_", $t), concat!("pq_few_", $t)),*, "pq_few_groups"] };
}
pub const NAMES: &[&str] = names!("q4k", "q5k", "q6k", "iq4xs", "iq4nl", "q80");
