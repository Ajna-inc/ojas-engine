//! The routed-expert layer for a prompt's many rows (`crate::experts`, `ExpertLayer::forward_prompt`).
//!
//! The choice of experts and their weights are those of `experts`, bit for bit. The products run on
//! the f16 tensor cores: weights unpacked from their own format to f16 in the block's memory, once for
//! up to 128 tokens, activations rounded to f16, sums over 64 of K in f16 and of those in f32. A block that has few tokens skips the
//! products of the others. Results differ from the exact path by the rounding to f16 (2^-12 of a value):
//! rows, and between the products runs of 64 values, carry a power of two that keeps them in range.
//!
//! | entry            | does                                                                  | launch |
//! |------------------|-----------------------------------------------------------------------|--------|
//! | `expp_route`     | `exp_route_wide`, but leaves the rows as f16 and a factor for each    | as that, 512 |
//! | `expp_gu`        | `silu(gate) * up` for up to 128 tokens of an expert by 128 outputs, f16 | shared blocks, then items x tiles; 512 |
//! | `expp_down`      | the down products of 256 outputs, a row for each pair, f16            | the same |
//! | `expp_combine`   | their weighted sum                                                    | 1-D over M * d / 4 |
//! | `expp_round4`    | rows of f16 rounded to what a 4-bit float (E2M1) with an 8-bit scale (UE4M3) for sixteen values holds | 1-D over rows, 256 |

/// The routing and grouping of `experts`, without its entries.
pub fn shared() -> String {
    let body = super::experts::BODY;
    let at = |s: &str| body.find(s).expect("a part of `experts`");
    let (few, tile, end) = (at("// a block takes two scores of one row"), at("// Q rows by Q scores a block"), at("EXP_ROUTE(exp_route, 16"));
    format!("{}{}{}", super::experts::shared(), &body[..few], &body[tile..end])
}

/// Shared memory of a block of `expp_gu` and of `expp_down`: a step of 256 rows and 128 tokens, and
/// for the first 256 of K of its rows in their own format. An SM has 100 KB at least.
pub const SHARED: [u32; 2] = [(256 + 128) * 144 + 256 * (128 + 16 + 32), (256 + 128) * 144];

pub const BODY: &str = r#"
#define EXP_W4(p) const unsigned char* p##0, const unsigned char* p##1, const unsigned char* p##2, const unsigned char* p##3
#define EXP_PQW(p) {p##0, p##1, p##2, p##3}
#define EXP_PQW_ARGS(p) p##0, p##1, p##2, p##3
#define EXPP_MAX 65504.f
struct __align__(8) ExppHalf4 { __half x, y, z, w; };
__device__ __forceinline__ __half expp_half(float v) { return __float2half_rn(fminf(fmaxf(v, -EXPP_MAX), EXPP_MAX)); }
__device__ __forceinline__ float expp_pow2(int e) { return __int_as_float((127 + e) << 23); }

// A row as f16 times a power of two that brings its largest value to [1/64, 1/32); `back` undoes it but for
// the 64 that `expp_tile` multiplies weights by.
struct ExppRows {
    __half* out; float* back;
    template <int T> __device__ __forceinline__ void row(const float* x, long long m, int d, float* top) const {
        const int tid = threadIdx.x;
        float mx = 0.f;
        for (int q = tid; q < d / 4; q += T) {
            const float4 f = ((const float4*)(x + m * d))[q];
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if ((tid & 31) == 0) top[tid >> 5] = mx;
        __syncthreads();
        mx = 0.f;
        for (int w = 0; w < T / 32; w++) mx = fmaxf(mx, top[w]);
        __syncthreads();
        const int e = min(max((__float_as_int(mx) >> 23) - 127, -110), 110);
        const float s = expp_pow2(-6 - e);
        if (tid == 0) back[m] = expp_pow2(e);
        for (int q = tid; q < d / 4; q += T) {
            const float4 f = ((const float4*)(x + m * d))[q];
            ExppHalf4 h;
            h.x = expp_half(f.x * s); h.y = expp_half(f.y * s); h.z = expp_half(f.z * s); h.w = expp_half(f.w * s);
            ((ExppHalf4*)(out + m * d))[q] = h;
        }
    }
};

extern "C" __global__ void __launch_bounds__(512, 1) expp_route(EXP_ROUTE_ARGS) {
    __shared__ __align__(16) float mem[2][32][132];
    __shared__ int flag;
    if (blockIdx.x + 1 == gridDim.x) {
        // the last column of blocks turns the rows to f16: `hi` takes them, `meta` their factors
        const ExppRows r = {(__half*)hi, (float*)meta};
        for (int m = 32 * blockIdx.y; m < min(M, 32 * (int)blockIdx.y + 32); m++) r.row<512>(x, m, d, mem[0][0]);
        return;
    }
    exp_route_tile<32, 8, 512>(mem, &flag, x, g, bias, logit, ids, wgt, hi, lo, meta, ctl, list, item, d, E, k, flags, scale, M, R);
}

// ---- products --------------------------------------------------------------------------------
// 256 rows of W by up to 128 tokens, 64 of K a step, unpacked to f16 in shared memory. The long rows of
// gate and up are read 256 of K at a time, which the card's memory serves faster, and wait in their own
// format in shared memory; the short ones of down go straight to f16.
// A warp takes 16 rows of W by all tokens. GLU: rows of W are eight of gate, eight of up, by turns.
#define EXPP_TOKENS 128
template <int F> struct ExppRaw {
    uint4 q[8][256], h[256];
    unsigned e[8][F == PQ_5K ? 256 : 1];
};
template <> struct ExppRaw<PQ_80> { char none; };                      // 64 bytes a step as it is
struct ExppStep { __half W[256][72], X[EXPP_TOKENS][72]; };
template <int F> struct ExppMem { ExppStep step; ExppRaw<F> raw; };
struct ExppWork { const int* list; int first, cnt; long long row0; int n0, N; };

// Four 32-blocks of a row of W on their way to `raw`.
template <int F> struct ExppFetch {
    uint4 q[4], h, e;
    __device__ __forceinline__ void get(const PqW& w, long long ib) {
        #pragma unroll
        for (int i = 0; i < 4; i++) q[i] = PQ_LD((const uint4*)w.nib + ib + i);
        if constexpr (F == PQ_5K) e = PQ_LD((const uint4*)(w.ext + 4 * ib));
        if constexpr (F == PQ_XS) { const uint2 t = PQ_LD((const uint2*)w.hdr + (ib >> 3)); h = make_uint4(t.x, t.y, 0u, 0u); }
        else h = PQ_LD((const uint4*)w.hdr + (ib >> 3));
    }
    __device__ __forceinline__ void put(ExppRaw<F>& r, int row, int half) const {
        #pragma unroll
        for (int i = 0; i < 4; i++) r.q[4 * half + i][row] = q[i];
        if (half == 0) r.h[row] = h;
        if constexpr (F == PQ_5K) {
            const unsigned v[4] = {e.x, e.y, e.z, e.w};
            #pragma unroll
            for (int i = 0; i < 4; i++) r.e[4 * half + i][row] = v[i];
        }
    }
};
template <int F> __device__ __forceinline__ PqB<F> expp_block(const ExppRaw<F>& r, int row, int b) {
    PqB<F> o;
    o.q = r.q[b][row]; o.j = b;
    if constexpr (F == PQ_5K) o.e.x = r.e[b][row];
    if constexpr (F == PQ_NL) o.h.x = ((const unsigned short*)&r.h[row])[b];
    else o.h = r.h[row];
    return o;
}

// The activations: rows of f16. The router's have a factor each, `back`; those between the products an
// exponent for every 64 values, `ex`: value = 64 x * 2^ex.
struct ExppActs { __half* x; float* back; signed char* ex; };

// Writes ox (GLU), or y, and for each of its rows the factor of it, `yf`.
template <int F, bool GLU, bool A32>
__device__ __forceinline__ void expp_tile(ExppStep& sm, ExppRaw<F>* raw, const ExppWork& a, const PqW& wa, const PqW& wb, const ExppActs& x, int div,
    const ExppActs& ox, __half* y, float* yf, int K) {
    const int tid = threadIdx.x, rg = (tid >> 5) * 16, lane = tid & 31, g = lane >> 2, j2 = 2 * (lane & 3), nb = K >> 5;
    auto place = [&](int c) { return a.list ? a.list[a.first + c] : a.first + c; };
    auto outrow = [&](int r) { return a.n0 + (GLU ? (r >> 4) * 8 + (r & 7) : r); };
    const int wr = tid >> 1, half = tid & 1, groups = (a.cnt + 15) >> 4;
    constexpr int XP = 2, NT = EXPP_TOKENS / 16;                 // pieces of X a thread, groups of 16 tokens
    const PqW& w = GLU && (wr & 8) ? wb : wa;
    const long long wrow = (a.row0 + min(outrow(wr), a.N - 1)) * nb;
    constexpr bool KEEP = GLU && F != PQ_80;
    ExppFetch<KEEP ? F : PQ_4K> far; PqB<F> near;
    // a token's 64 values are eight threads' work
    long long xat[XP]; int xrow[XP], top[XP]; uint4 xf[XP]; float xs[XP];
    #pragma unroll
    for (int s = 0; s < XP; s++) {
        const int m = (tid >> 3) + 64 * s;
        xrow[s] = m < a.cnt ? place(m) / div : -1; xat[s] = (long long)xrow[s] * K + 8 * (tid & 7);
        top[s] = -127;
        if (!GLU && xrow[s] >= 0) {
            for (int t = 0; t < K / 64; t++) top[s] = max(top[s], (int)x.ex[(long long)xrow[s] * (K / 64) + t]);
            if (a.n0 == 0 && (tid & 7) == 0) yf[place(m)] = expp_pow2(max(top[s] + 2, -126));
        }
    }
    auto fetchx = [&](int k) {
        #pragma unroll
        for (int s = 0; s < XP; s++) {
            xf[s] = xrow[s] >= 0 ? *(const uint4*)(x.x + xat[s] + k) : make_uint4(0u, 0u, 0u, 0u);
            if (!GLU) xs[s] = xrow[s] >= 0 ? expp_pow2(max(x.ex[(long long)xrow[s] * (K / 64) + k / 64] - top[s], -25)) : 0.f;
        }
    };
    auto put = [&](int k) {
        unsigned o[8]; float a0, a1, c;
        if constexpr (!KEEP) { near.words(o); near.scale(a0, a1, c); }
        else { const PqB<F> b = expp_block<F>(*raw, wr, ((k >> 5) & 7) + half); b.words(o); b.scale(a0, a1, c); }
        // all in halves, conversions being slow: a byte v below 0x64 is 1024 + v, so 1152 less gives the
        // integer; its scale and offset, rounded once a block, are 64 times too large, X that much smaller.
        // Codes from 0 up are taken from their middle, which leaves a small offset to round
        const float mid = PqB<F>::OFFSET ? (F == PQ_5K ? 16.f : 8.f) : 0.f;
        c = fmaf(mid, a0, c);
        const __half2 ha0 = __float22half2_rn(make_float2(64.f * a0, 64.f * a0)), hc = __float22half2_rn(make_float2(64.f * c, 64.f * c)),
                      ha1 = PqB<F>::HALVES ? __float22half2_rn(make_float2(64.f * a1, 64.f * a1)) : ha0, off = __float22half2_rn(make_float2(-1152.f - mid, -1152.f - mid));
        uint4* d = (uint4*)&sm.W[wr][32 * half];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const __half2 s = PqB<F>::HALVES && i >= 2 ? ha1 : ha0;
            unsigned h[4];
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                const unsigned v = __byte_perm(o[2 * i + (e >> 1)] ^ 0x80808080u, 0x64u, e & 1 ? 0x4342u : 0x4140u);
                const __half2 w2 = __hfma2(__hadd2(*(const __half2*)&v, off), s, hc);
                h[e] = *(const unsigned*)&w2;
            }
            d[i] = make_uint4(h[0], h[1], h[2], h[3]);
        }
        #pragma unroll
        for (int s = 0; s < XP; s++) {
            uint4 v = xf[s];
            if (!GLU) {
                const __half2 f = __float22half2_rn(make_float2(xs[s], xs[s]));
                __half2* h = (__half2*)&v;
                #pragma unroll
                for (int i = 0; i < 4; i++) h[i] = __hmul2(h[i], f);
            }
            *(uint4*)&sm.X[(tid >> 3) + 64 * s][8 * (tid & 7)] = v;
        }
    };
    float acc[2 * NT][4];
    #pragma unroll
    for (int i = 0; i < 8 * NT; i++) acc[i >> 2][i & 3] = 0.f;
    if constexpr (!KEEP) near.fetch(w, wrow + half); else far.get(w, wrow + 4 * half);
    fetchx(0);
    for (int k = 0; k < K; k += 64) {
        if constexpr (KEEP) {
            if ((k & 255) == 0) {
                far.put(*raw, wr, half);
                __syncthreads();
                if (k + 256 < K) far.get(w, wrow + ((k + 256) >> 5) + 4 * half);
            }
        }
        put(k);
        __syncthreads();
        if (k + 64 < K) {
            if constexpr (!KEEP) near.fetch(w, wrow + ((k + 64) >> 5) + half);
            fetchx(k + 64);
        }
        // a step is summed in f16, twice as fast as in f32, the steps in f32 (A32: the sums in f32 all along)
        #pragma unroll
        for (int t0 = 0; t0 < NT; t0 += 2) {           // 32 tokens
            if (t0 >= groups) continue;
            unsigned r[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                unsigned p[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(p[0]), "=r"(p[1]), "=r"(p[2]), "=r"(p[3]) : "r"((unsigned)__cvta_generic_to_shared(&sm.W[rg + (lane & 15)][16 * q + 8 * (lane >> 4)])));
                #pragma unroll
                for (int t = 0; t < 2; t++) {
                    if (t0 + t >= groups) continue;
                    unsigned b[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"((unsigned)__cvta_generic_to_shared(&sm.X[16 * (t0 + t) + 8 * (lane >> 4) + (lane & 7)][16 * q + 8 * ((lane >> 3) & 1)])));
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        if constexpr (A32) {
                            float* d = acc[2 * (t0 + t) + h];
                            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(b[2 * h]), "r"(b[2 * h + 1]));
                        } else {
                            asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                                : "+r"(r[2 * t + h][0]), "+r"(r[2 * t + h][1]) : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(b[2 * h]), "r"(b[2 * h + 1]));
                        }
                    }
                }
            }
            if constexpr (!A32) {
                #pragma unroll
                for (int h = 0; h < 4; h++)
                    #pragma unroll
                    for (int i = 0; i < 2; i++) {
                        const float2 f = __half22float2(*(const __half2*)&r[h][i]);
                        acc[2 * t0 + h][2 * i] += f.x; acc[2 * t0 + h][2 * i + 1] += f.y;
                    }
            }
        }
        __syncthreads();
    }
    if (!GLU) {
        #pragma unroll
        for (int t = 0; t < 2 * NT; t++)
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                const int m = 8 * t + j2 + c;
                if (m >= a.cnt) continue;
                const int n = outrow(rg + g);
                __half* o = y + (long long)place(m) * a.N + n;
                if (n < a.N) o[0] = expp_half(acc[t][c] * 0.25f);
                if (n + 8 < a.N) o[8] = expp_half(acc[t][2 + c] * 0.25f);
            }
        return;
    }
    // a token's outputs meet over the warps, 64 of them for a common exponent
    float* sp = (float*)&sm;
    #pragma unroll
    for (int t = 0; t < 2 * NT; t++)
        #pragma unroll
        for (int c = 0; c < 2; c++) {
            const int m = 8 * t + j2 + c;
            const float f = m < a.cnt ? x.back[place(m) / div] : 0.f, u = acc[t][c] * f, v = acc[t][2 + c] * f;
            sp[128 * m + outrow(rg + g) - a.n0] = (u / (1.0f + expf(-u))) * v;
        }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        const int c = (tid >> 3) + 64 * s, m = c >> 1, n = (c & 1) * 64;
        const float4 lo = *(const float4*)(sp + 64 * c + 8 * (tid & 7)), hi = *(const float4*)(sp + 64 * c + 8 * (tid & 7) + 4);
        float mx = fmaxf(fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(lo.z), fabsf(lo.w))), fmaxf(fmaxf(fabsf(hi.x), fabsf(hi.y)), fmaxf(fabsf(hi.z), fabsf(hi.w))));
        #pragma unroll
        for (int o = 1; o < 8; o += o) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (m >= a.cnt || a.n0 + n >= a.N) continue;
        // the largest comes to lie in [1/64, 1/32), 64 being in the weights
        const int e = min(max((__float_as_int(mx) >> 23) - 127, -118), 118);
        const float f = expp_pow2(-6 - e);
        const long long at = (long long)place(m) * a.N + a.n0 + n;
        const __half2 h[4] = {__float22half2_rn(make_float2(lo.x * f, lo.y * f)), __float22half2_rn(make_float2(lo.z * f, lo.w * f)),
                              __float22half2_rn(make_float2(hi.x * f, hi.y * f)), __float22half2_rn(make_float2(hi.z * f, hi.w * f))};
        *(uint4*)(ox.x + at + 8 * (tid & 7)) = make_uint4(*(unsigned*)&h[0], *(unsigned*)&h[1], *(unsigned*)&h[2], *(unsigned*)&h[3]);
        if ((tid & 7) == 0) ox.ex[at >> 6] = (signed char)e;
    }
}

// the blocks of a launch: as `EXP_FIND` of `experts`
#define EXPP_FIND(TILE) \
    const int st = (Ns + (TILE) - 1) / (TILE), sb = st * ((M + EXPP_TOKENS - 1) / EXPP_TOKENS), nt = (N + (TILE) - 1) / (TILE); \
    ExppWork a; \
    const int b = blockIdx.x; \
    const bool sh = b < sb; \
    if (sh) { \
        a.list = nullptr; a.first = b / st * EXPP_TOKENS; a.cnt = min(EXPP_TOKENS, M - a.first); a.row0 = 0; a.n0 = b % st * (TILE); a.N = Ns; \
    } else { \
        const int i = (b - sb) / nt; \
        if (i >= (int)*ctl) return; \
        const int4 it = item[i]; \
        a.list = list; a.first = it.y; a.cnt = it.z; a.row0 = (long long)it.x * N; a.n0 = (b - sb) % nt * (TILE); a.N = N; \
    }
extern __shared__ __align__(16) unsigned char expp_sm[];

template <bool A32> __device__ __forceinline__ void expp_gu_body(__half* x, float* back, const unsigned* ctl, const int4* item, const int* list, __half* act, signed char* ex,
    EXP_W4(g), EXP_W4(u), EXP_W4(sg), EXP_W4(su), int K, int N, int k, int F0, int Ns, int Fs, int M) {
    EXPP_FIND(128)
    const PqW wa = sh ? PqW EXP_PQW(sg) : PqW EXP_PQW(g), wb = sh ? PqW EXP_PQW(su) : PqW EXP_PQW(u);
    const long long at = sh ? (long long)M * k * N : 0;
    const ExppActs in = {x, back, nullptr}, out = {act + at, nullptr, ex + at / 64};
    #define DO(F) if constexpr (F != PQ_6K) { ExppMem<F>& sm = *(ExppMem<F>*)expp_sm; expp_tile<F, true, A32>(sm.step, &sm.raw, a, wa, wb, in, sh ? 1 : k, out, nullptr, nullptr, K); }
    EXP_EACH(sh ? Fs : F0, DO)
    #undef DO
}

// Kx wide activations, Ks the shared expert's; N outputs
template <bool A32> __device__ __forceinline__ void expp_down_body(__half* act, signed char* ex, const unsigned* ctl, const int4* item, const int* list, __half* y, float* yf,
    EXP_W4(w), EXP_W4(s), int Kx, int N, int k, int F0, int Ks, int Fs, int M) {
    const int Ns = Ks ? N : 0;
    EXPP_FIND(256)
    const PqW wa = sh ? PqW EXP_PQW(s) : PqW EXP_PQW(w);
    const long long at = sh ? (long long)M * k * Kx : 0;
    const ExppActs in = {act + at, nullptr, ex + at / 64};
    __half* out = sh ? y + (long long)M * k * N : y;
    yf += sh ? (long long)M * k : 0;
    const int K = sh ? Ks : Kx;
    #define DO(F) expp_tile<F, false, A32>(*(ExppStep*)expp_sm, nullptr, a, wa, wa, in, 1, in, out, yf, K);
    EXP_EACH(sh ? Fs : F0, DO)
    #undef DO
}

extern "C" __global__ void __launch_bounds__(512, 1) expp_gu(__half* x, float* back, const unsigned* ctl, const int4* item, const int* list, __half* act, signed char* ex,
    EXP_W4(g), EXP_W4(u), EXP_W4(sg), EXP_W4(su), int K, int N, int k, int F0, int Ns, int Fs, int M) {
    expp_gu_body<false>(x, back, ctl, item, list, act, ex, EXP_PQW_ARGS(g), EXP_PQW_ARGS(u), EXP_PQW_ARGS(sg), EXP_PQW_ARGS(su), K, N, k, F0, Ns, Fs, M);
}
extern "C" __global__ void __launch_bounds__(512, 1) expp_gu32(__half* x, float* back, const unsigned* ctl, const int4* item, const int* list, __half* act, signed char* ex,
    EXP_W4(g), EXP_W4(u), EXP_W4(sg), EXP_W4(su), int K, int N, int k, int F0, int Ns, int Fs, int M) {
    expp_gu_body<true>(x, back, ctl, item, list, act, ex, EXP_PQW_ARGS(g), EXP_PQW_ARGS(u), EXP_PQW_ARGS(sg), EXP_PQW_ARGS(su), K, N, k, F0, Ns, Fs, M);
}
extern "C" __global__ void __launch_bounds__(512, 1) expp_down(__half* act, signed char* ex, const unsigned* ctl, const int4* item, const int* list, __half* y, float* yf,
    EXP_W4(w), EXP_W4(s), int Kx, int N, int k, int F0, int Ks, int Fs, int M) {
    expp_down_body<false>(act, ex, ctl, item, list, y, yf, EXP_PQW_ARGS(w), EXP_PQW_ARGS(s), Kx, N, k, F0, Ks, Fs, M);
}
extern "C" __global__ void __launch_bounds__(512, 1) expp_down32(__half* act, signed char* ex, const unsigned* ctl, const int4* item, const int* list, __half* y, float* yf,
    EXP_W4(w), EXP_W4(s), int Kx, int N, int k, int F0, int Ks, int Fs, int M) {
    expp_down_body<true>(act, ex, ctl, item, list, y, yf, EXP_PQW_ARGS(w), EXP_PQW_ARGS(s), Kx, N, k, F0, Ks, Fs, M);
}

extern "C" __global__ void expp_combine(const __half* y, const float* yf, const float* wgt, float* out, int d, int k, int shared, int M, int accum) {
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int m = (int)(q / (d / 4)), i = (int)(q % (d / 4));
    if (m >= M) return;
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j0 = 0; j0 < k + shared; j0 += 9) {
        ExppHalf4 v[9]; float w[9], f[9];
        #pragma unroll
        for (int c = 0; c < 9; c++) if (j0 + c < k + shared) {
            const int j = j0 + c;
            const long long r = j < k ? (long long)m * k + j : (long long)M * k + m;
            v[c] = ((const ExppHalf4*)(y + r * d))[i];
            w[c] = __ldg(wgt + (long long)m * (k + 1) + j); f[c] = __ldg(yf + r);
        }
        #pragma unroll
        for (int c = 0; c < 9; c++) if (j0 + c < k + shared) {
            const float t = w[c] * f[c];
            s[0] = fmaf(t, __half2float(v[c].x), s[0]); s[1] = fmaf(t, __half2float(v[c].y), s[1]);
            s[2] = fmaf(t, __half2float(v[c].z), s[2]); s[3] = fmaf(t, __half2float(v[c].w), s[3]);
        }
    }
    float4* o = (float4*)(out + (long long)m * d) + i;
    float4 r = make_float4(s[0], s[1], s[2], s[3]);
    if (accum) { const float4 p = *o; r.x += p.x; r.y += p.y; r.z += p.z; r.w += p.w; }
    *o = r;
}

// The value of UE4M3 nearest to v in [0, 448].
__device__ __forceinline__ float expp_ue4m3(float v) {
    const float step = v < expp_pow2(-6) ? expp_pow2(-9) : __int_as_float((__float_as_int(v) & 0x7f800000) - (3 << 23));
    return fminf(rintf(v / step) * step, 448.f);
}
// The value of E2M1 nearest to v: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
__device__ __forceinline__ float expp_e2m1(float v) {
    const float a = fabsf(v), r = a < 2.f ? rintf(a * 2.f) * 0.5f : a < 4.f ? rintf(a) : rintf(a * 0.5f) * 2.f;
    return copysignf(fminf(r, 6.f), v);
}
// Rows of d in place. A row's factor takes its largest value to 6 * 448; a thread has sixteen values.
extern "C" __global__ void __launch_bounds__(256) expp_round4(__half* x, const signed char* ex, int d, int M, int exps) {
    __shared__ float top[8];
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    x += (long long)m * d;
    // a run of 64 values against the row's largest exponent
    int most = -127;
    if (exps) { ex += (long long)m * (d / 64); for (int t = 0; t < d / 64; t++) most = max(most, (int)ex[t]); }
    auto unit = [&](int i) { return exps ? expp_pow2(max(ex[i >> 6] - most, -126)) : 1.f; };
    float mx = 0.f;
    for (int i = tid; i < d; i += 256) mx = fmaxf(mx, fabsf(__half2float(x[i])) * unit(i));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) top[tid >> 5] = mx;
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 8; w++) mx = fmaxf(mx, top[w]);
    if (!(mx > 0.f)) return;
    const float gs = mx / (6.f * 448.f);
    for (int c = tid; c < d / 16; c += 256) {
        const float un = unit(16 * c);
        float v[16], t = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; i++) { v[i] = __half2float(x[16 * c + i]) * un / gs; t = fmaxf(t, fabsf(v[i])); }
        const float s = expp_ue4m3(t / 6.f);
        #pragma unroll
        for (int i = 0; i < 16; i++) x[16 * c + i] = __float2half_rn(s > 0.f ? expp_e2m1(v[i] / s) * s * gs / un : 0.f);
    }
}
"#;

pub const NAMES: &[&str] = &["expp_route", "expp_gu", "expp_down", "expp_gu32", "expp_down32", "expp_combine", "expp_round4"];
