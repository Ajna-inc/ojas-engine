//! Kernels of the DFlash 2 draft model (`crate::qwen35`, `qwen35_dflash.rs`); the algorithm is in
//! `docs/plans/WP24-dflash2-drafter.md`. Its matmuls are the planar ones of `pq_few`, its attention
//! `q35_attn_128_h`.
//!
//! | entry           | buffers                                   | scalars                                       | launch |
//! |-----------------|-------------------------------------------|-----------------------------------------------|--------|
//! | `dflash_tap`    | x, ring, ctl                              | d, M, tap, taps, ring rows                    | 1-D over M * d |
//! | `dflash_heads`  | src, w, ctl, dst(f32), cache(half)        | M, width, col, heads, hd, theta, eps, flags | `[ceil(M * heads / 4)]`, 128 |
//! | `dflash_conv`   | x, e, base, y                             | d, group, M, side, accum                      | 1-D over M * d |
//! | `dflash_top`    | logits, ids, val, idx                     | N, ldn, k, given, near, jump                  | `[ceil(N / 2048), M]`, 256 |
//! | `dflash_*_slots` | the same for rows of several sequences, `dflash_attn_slots` their attention | | |
//! | `dflash_gather` | ring, at, out                             | wide, M                                       | 1-D over M * wide |
//! | `dflash_select` | val, idx, z, prev, next, ids, prob, score | M, k                                          | `[1]`, 256 |
pub const BODY: &str = r#"
// ring[(ctl[0] + i) % rows][tap] = x[i]: the residual rows a layer leaves, kept by position. The
// position comes from the device, so a recorded step can hold this launch.
extern "C" __global__ void dflash_tap(const float* x, float* ring, const unsigned* ctl, unsigned d, unsigned M,
    unsigned tap, unsigned taps, unsigned rows) {
    for (unsigned g = blockIdx.x * blockDim.x + threadIdx.x; g < M * d; g += gridDim.x * blockDim.x) {
        const unsigned i = g / d, c = g % d;
        ring[((size_t)((ctl[0] + i) % rows) * taps + tap) * d + c] = x[g];
    }
}

// Heads of `hd` values from columns [col, col + heads * hd) of M rows `width` wide. ROPE: normed
// with the weight w and turned to the row's position ctl[0] + m (first half with second half).
// CACHE: written as f16 to cache row ctl[1] + m, else as f32 to dst row m. A warp a head.
#define DF_ROPE 1
#define DF_CACHE 2
// `tab`: rows of several sequences, each with a line of its own (DF_LINE words: position, cache row,
// slot, first and last + 1 of the cache rows its block sees); a slot has `slot_rows` cache rows.
#define DF_LINE 8
__device__ __forceinline__ void df_heads(const float* src, const float* w, const unsigned* ctl, const unsigned* tab, unsigned slot_rows, float* dst, __half* cache,
    unsigned M, unsigned width, unsigned col, unsigned heads, unsigned hd, float theta, float eps, unsigned flags) {
    const unsigned g = blockIdx.x * 4u + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (g >= M * heads) return;
    const unsigned m = g / heads, h = g % heads, half = hd / 2u;
    const float* s = src + (size_t)m * width + col + h * hd;
    float inv = 1.f;
    if (flags & DF_ROPE) {
        float ss = 0.f;
        for (unsigned i = lane; i < hd; i += 32u) ss += s[i] * s[i];
        inv = rsqrtf(warp_all_sum(ss) / (float)hd + eps);
    }
    const unsigned* line = tab ? tab + m * DF_LINE : nullptr;
    const unsigned pos = tab ? line[0] : ctl[0] + m;
    const size_t row = !(flags & DF_CACHE) ? m : tab ? (size_t)line[2] * slot_rows + line[1] : ctl[1] + m;
    const size_t at = row * heads * hd + h * hd;
    for (unsigned j = lane; j < half; j += 32u) {
        float a = s[j], b = s[j + half];
        if (flags & DF_ROPE) {
            a *= inv * w[j]; b *= inv * w[j + half];
            float sn, cs;
            sincosf((float)pos * powf(theta, -2.f * (float)j / (float)hd), &sn, &cs);
            const float t = a * cs - b * sn;
            b = a * sn + b * cs; a = t;
        }
        if (flags & DF_CACHE) { cache[at + j] = __float2half_rn(a); cache[at + j + half] = __float2half_rn(b); }
        else { dst[at + j] = a; dst[at + j + half] = b; }
    }
}

extern "C" __global__ void dflash_heads(const float* src, const float* w, const unsigned* ctl, float* dst, __half* cache,
    unsigned M, unsigned width, unsigned col, unsigned heads, unsigned hd, float theta, float eps, unsigned flags) {
    df_heads(src, w, ctl, nullptr, 0u, dst, cache, M, width, col, heads, hd, theta, eps, flags);
}
extern "C" __global__ void dflash_heads_slots(const float* src, const float* w, const unsigned* tab, float* dst, __half* cache,
    unsigned M, unsigned width, unsigned col, unsigned heads, unsigned hd, float theta, float eps, unsigned flags, unsigned slot_rows) {
    df_heads(src, w, nullptr, tab, slot_rows, dst, cache, M, width, col, heads, hd, theta, eps, flags);
}

// Attention of one head of one row of a block of several sequences' rows over the cache rows its
// line names, not causal within them; a split of `chunk` keys a block, shared by its warps. The
// partial results are merged by `q35_attn_merge`; a split with no keys leaves one that counts nothing.
extern "C" __global__ void dflash_attn_slots(const float* q, const __half* kc, const __half* vc, float* po, float* pml, const unsigned* tab,
    unsigned heads, unsigned group, unsigned kvdim, unsigned slot_rows, unsigned chunk, float scale) {
    __shared__ float part[8][128], mm[8], ll[8];
    const unsigned r = blockIdx.x, h = blockIdx.y, z = blockIdx.z, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const unsigned* line = tab + r * DF_LINE;
    const size_t from = ((size_t)line[2] * slot_rows + line[3]) * kvdim + (h / group) * 128u + lane;
    const unsigned total = line[4] - line[3], each = chunk / warps, lo = min(z * chunk + warp * each, total), hi = min(lo + each, total);
    const float* qp = q + ((size_t)r * heads + h) * 128u + lane;
    float qv[4], acc[4], m = -1e30f, l = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; i++) { qv[i] = qp[32 * i]; acc[i] = 0.f; }
    for (unsigned t = lo; t < hi; t++) {
        const __half *k = kc + from + (size_t)t * kvdim, *v = vc + from + (size_t)t * kvdim;
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; i++) s = fmaf(qv[i], __half2float(k[32 * i]), s);
        s = warp_all_sum(s) * scale;
        const float n = fmaxf(m, s), c = expf(m - n), p = expf(s - n);
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[i] = fmaf(p, __half2float(v[32 * i]), acc[i] * c);
        l = l * c + p; m = n;
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) part[warp][lane + 32 * i] = acc[i];
    if (lane == 0) { mm[warp] = m; ll[warp] = l; }
    __syncthreads();
    if (threadIdx.x >= 128u) return;
    float mx = mm[0], den = 0.f, num = 0.f;
    for (unsigned w = 1; w < warps; w++) mx = fmaxf(mx, mm[w]);
    for (unsigned w = 0; w < warps; w++) { const float e = expf(mm[w] - mx); den += ll[w] * e; num += part[w][threadIdx.x] * e; }
    const size_t at = ((size_t)z * gridDim.x + r) * heads + h;
    po[at * 128u + threadIdx.x] = num;
    if (threadIdx.x == 0) { pml[2 * at] = mx; pml[2 * at + 1] = den; }
}

// The rows a layer leaves of a step of several sequences, each kept in the ring of its slot. `tab`:
// the step's lines (`kernels::slots`), a row's own first cache row, slot and number from word 8 on.
extern "C" __global__ void dflash_tap_slots(const float* x, float* ring, const unsigned* tab, unsigned d, unsigned M,
    unsigned tap, unsigned taps, unsigned rows) {
    for (unsigned g = blockIdx.x * blockDim.x + threadIdx.x; g < M * d; g += gridDim.x * blockDim.x) {
        const unsigned i = g / d, c = g % d, *line = tab + i * 16u + 8u;
        ring[(((size_t)line[2] * rows + (line[0] + line[3]) % rows) * taps + tap) * d + c] = x[g];
    }
}
// out[i] = ring[at[i]], rows of `wide` values.
extern "C" __global__ void dflash_gather(const float* ring, const unsigned* at, float* out, unsigned wide, unsigned M) {
    for (unsigned g = blockIdx.x * blockDim.x + threadIdx.x; g < M * wide; g += gridDim.x * blockDim.x) out[g] = ring[(size_t)at[g / wide] * wide + g % wide];
}
// The three launches of dflash_heads a block's projections [heads | kv heads | kv heads] need, in one.
// `tab`: as in df_heads.
__device__ __forceinline__ void df_qkv(const float* src, const float* qw, const float* kw, const unsigned* ctl, const unsigned* tab, unsigned slot_rows,
    float* q, __half* kc, __half* vc, unsigned M, unsigned width, unsigned heads, unsigned kv, unsigned hd, float theta, float eps) {
    const unsigned g = blockIdx.x * 4u + (threadIdx.x >> 5), lane = threadIdx.x & 31u, all = heads + 2u * kv;
    if (g >= M * all) return;
    const unsigned m = g / all, h = g % all, half = hd / 2u;
    const float* s = src + (size_t)m * width + h * hd;
    const bool isq = h < heads, isv = h >= heads + kv;
    const float* w = isq ? qw : kw;
    float inv = 1.f;
    if (!isv) {
        float ss = 0.f;
        for (unsigned i = lane; i < hd; i += 32u) ss += s[i] * s[i];
        inv = rsqrtf(warp_all_sum(ss) / (float)hd + eps);
    }
    const unsigned* line = tab ? tab + m * DF_LINE : nullptr;
    const unsigned pos = tab ? line[0] : ctl[0] + m;
    const size_t row = isq ? m : tab ? (size_t)line[2] * slot_rows + line[1] : ctl[1] + m;
    const size_t at = isq ? row * heads * hd + h * hd : row * kv * hd + (h - heads - (isv ? kv : 0u)) * hd;
    for (unsigned j = lane; j < half; j += 32u) {
        float a = s[j], b = s[j + half];
        if (!isv) {
            a *= inv * w[j]; b *= inv * w[j + half];
            float sn, cs;
            sincosf((float)pos * powf(theta, -2.f * (float)j / (float)hd), &sn, &cs);
            const float t = a * cs - b * sn;
            b = a * sn + b * cs; a = t;
        }
        if (isq) { q[at + j] = a; q[at + j + half] = b; }
        else { __half* o = isv ? vc : kc; o[at + j] = __float2half_rn(a); o[at + j + half] = __float2half_rn(b); }
    }
}
extern "C" __global__ void dflash_qkv(const float* src, const float* qw, const float* kw, const unsigned* ctl, float* q, __half* kc, __half* vc,
    unsigned M, unsigned width, unsigned heads, unsigned kv, unsigned hd, float theta, float eps) {
    df_qkv(src, qw, kw, ctl, nullptr, 0u, q, kc, vc, M, width, heads, kv, hd, theta, eps);
}
extern "C" __global__ void dflash_qkv_slots(const float* src, const float* qw, const float* kw, const unsigned* tab, float* q, __half* kc, __half* vc,
    unsigned M, unsigned width, unsigned heads, unsigned kv, unsigned hd, float theta, float eps, unsigned slot_rows) {
    df_qkv(src, qw, kw, nullptr, tab, slot_rows, q, kc, vc, M, width, heads, kv, hd, theta, eps);
}

// Two taps over the rows of a block, the kernel of each being base[side][tap][c] plus what the row
// projected for the channel's group: y[t][c] (+)= sum_o (base + e[t][side][o][c / group]) x[t - o][c].
extern "C" __global__ void dflash_conv(const float* x, const float* e, const float* base, float* y,
    unsigned d, unsigned group, unsigned M, unsigned side, unsigned accum) {
    const unsigned groups = d / group;
    for (unsigned g = blockIdx.x * blockDim.x + threadIdx.x; g < M * d; g += gridDim.x * blockDim.x) {
        const unsigned t = g / d, c = g % d;
        const float* et = e + (t * 4u + side * 2u) * groups + c / group;
        const float* b = base + side * 2u * d + c;
        float v = (b[0] + et[0]) * x[g];
        if (t) v += (b[d] + et[groups]) * x[g - d];
        y[g] = accum ? y[g] + v : v;
    }
}

// What two taps give for the four channels from c on of row t (dflash_conv), which share a group, of
// x[t - o] = v[o] and an `e` in `parts` sums of M rows each. The launches of a block run most of
// their code once, so it is kept short: loops stay loops.
__device__ __forceinline__ float4 df_taps(const float4 (&v)[2], const float* e, const float* base, unsigned t, unsigned c, unsigned groups, unsigned d,
    unsigned group, unsigned M, unsigned side, unsigned parts) {
    float s[2] = {0.f, 0.f};
    const float* at = e + ((size_t)t * 4u + side * 2u) * groups + c / group;
    #pragma unroll 1
    for (unsigned z = 0; z < parts; z++, at += (size_t)M * 4u * groups) { s[0] += at[0]; s[1] += at[groups]; }
    const float4 b0 = *(const float4*)(base + side * 2u * d + c), b1 = *(const float4*)(base + (side * 2u + 1u) * d + c);
    const float4 a = v[0], b = v[1];
    return make_float4((b0.x + s[0]) * a.x + (b1.x + s[1]) * b.x, (b0.y + s[0]) * a.y + (b1.y + s[1]) * b.y,
                       (b0.z + s[0]) * a.z + (b1.z + s[1]) * b.z, (b0.w + s[0]) * a.w + (b1.w + s[1]) * b.w);
}

// A row a block, eight values a thread. First x += the taps over y (side 1; y in `yparts` sums, 0:
// nothing to add), then h = rmsnorm(x) w, and h quantised as pq_quant2 does (`quant`). `run`: rows
// of a block, where the M rows are those of several.
extern "C" __global__ void __launch_bounds__(1024) dflash_norm(float* x, const float* y, const float* e, const float* base, const float* w, float* h,
    signed char* hi, signed char* lo, float2* meta, unsigned d, unsigned group, unsigned M, unsigned yparts, unsigned parts, float eps, unsigned quant, unsigned run) {
    __shared__ float part[32];
    const unsigned m = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, ts = blockDim.x, nq = d >> 2, groups = d / group;
    float4 a[2]; float ss = 0.f;
    if (tid < 32u) part[tid] = 0.f;
    #pragma unroll 1
    for (unsigned u = 0; u < 2u; u++) {
        const unsigned q = tid + u * ts;
        a[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q >= nq) continue;
        float4* xq = (float4*)(x + (size_t)m * d) + q;
        a[u] = *xq;
        if (yparts) {
            float4 in[2] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};
            const float4* yq = (const float4*)(y + (size_t)m * d) + q;
            #pragma unroll 1
            for (unsigned z = 0; z < yparts; z++, yq += (size_t)M * nq) {
                const float4 p = yq[0];
                in[0].x += p.x; in[0].y += p.y; in[0].z += p.z; in[0].w += p.w;
                if (m % run) { const float4 r = *(yq - nq); in[1].x += r.x; in[1].y += r.y; in[1].z += r.z; in[1].w += r.w; }
            }
            const float4 r = df_taps(in, e, base, m, 4u * q, groups, d, group, M, 1u, parts);
            a[u].x += r.x; a[u].y += r.y; a[u].z += r.z; a[u].w += r.w;
            *xq = a[u];
        }
        ss += a[u].x * a[u].x + a[u].y * a[u].y + a[u].z * a[u].z + a[u].w * a[u].w;
    }
    __syncthreads();
    ss = warp_all_sum(ss);
    if (lane == 0) part[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf(warp_all_sum(part[lane]) / (float)d + eps);
    #pragma unroll 1
    for (unsigned u = 0; u < 2u; u++) {
        const unsigned q = tid + u * ts;
        const bool in = q < nq;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (in) {
            const float4 wq = ((const float4*)w)[q];
            v[0] = a[u].x * (inv * wq.x); v[1] = a[u].y * (inv * wq.y); v[2] = a[u].z * (inv * wq.z); v[3] = a[u].w * (inv * wq.w);
            ((float4*)(h + (size_t)m * d))[q] = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (quant) pq_store_quad<2>(v, in, (long long)m * (d >> 5) + (q >> 3), hi, lo, meta);
    }
}

// dflash_conv of side 0 over h, its result only quantised.
extern "C" __global__ void dflash_conv_quant(const float* h, const float* e, const float* base, signed char* hi, signed char* lo, float2* meta,
    unsigned d, unsigned group, unsigned M, unsigned parts, unsigned run) {
    const unsigned q = blockIdx.x * blockDim.x + threadIdx.x, nq = d >> 2, t = q / nq, c = 4u * (q % nq);
    const bool in = q < M * nq;
    float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
    if (in) {
        const float4* hq = (const float4*)h + q;
        const float4 x[2] = {hq[0], t % run ? *(hq - nq) : r};
        r = df_taps(x, e, base, t, c, d / group, d, group, M, 0u, parts);
    }
    const float v[4] = {r.x, r.y, r.z, r.w};
    pq_store_quad<2>(v, in, (long long)(q >> 3), hi, lo, meta);
}

// q35_attn_merge and pq_quant2 in one: a warp a head of 128 values.
extern "C" __global__ void dflash_merge_quant(const float* po, const float* pml, signed char* hi, signed char* lo, float2* meta,
    unsigned heads, unsigned M, unsigned splits) {
    const unsigned g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (g >= M * heads) return;
    float mx = -3.4e38f, den = 0.f, v[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (unsigned z = 0; z < splits; z++) mx = fmaxf(mx, pml[2u * ((size_t)z * M * heads + g)]);
    #pragma unroll 1
    for (unsigned z = 0; z < splits; z++) {
        const size_t p = (size_t)z * M * heads + g;
        const float l = pml[2u * p + 1u], s = expf(pml[2u * p] - mx);
        if (l == 0.f) continue;
        const float4 a = *(const float4*)(po + p * 128u + 4u * lane);
        den += l * s; v[0] += a.x * s; v[1] += a.y * s; v[2] += a.z * s; v[3] += a.w * s;
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) v[i] = den > 0.f ? v[i] / den : 0.f;
    pq_store_quad<2>(v, true, (long long)g * 4 + (lane >> 3), hi, lo, meta);
}

// The k largest of a piece of 2048 values, largest first (the lower index among equals), to
// val/idx[row * pieces + piece][k]. `given`: the values' indices are in ids, else their columns:
// a second launch over the first one's answers gives the k largest of the row. Columns from `near`
// on stand for tokens `jump` further.
extern "C" __global__ void dflash_top(const float* logits, const unsigned* ids, float* val, unsigned* idx,
    unsigned N, unsigned ldn, unsigned k, unsigned given, unsigned near, unsigned jump) {
    __shared__ float sv[8]; __shared__ unsigned si[8];
    const unsigned tid = threadIdx.x, row = blockIdx.y, first = blockIdx.x * 2048u;
    float v[8]; unsigned id[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned c = first + tid + 256u * i;
        const size_t at = (size_t)row * ldn + c;
        v[i] = c < N ? logits[at] : -3.4e38f;
        id[i] = c < N ? (given ? ids[at] : c < near ? c : c + jump) : 0xffffffffu;
    }
    const size_t out = ((size_t)row * gridDim.x + blockIdx.x) * k;
    for (unsigned r = 0; r < k; r++) {
        float bv = v[0]; unsigned bi = id[0];
        #pragma unroll
        for (int i = 1; i < 8; i++) if (v[i] > bv || (v[i] == bv && id[i] < bi)) { bv = v[i]; bi = id[i]; }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float a = __shfl_xor_sync(0xffffffffu, bv, o); const unsigned b = __shfl_xor_sync(0xffffffffu, bi, o);
            if (a > bv || (a == bv && b < bi)) { bv = a; bi = b; }
        }
        if ((tid & 31u) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
        __syncthreads();
        bv = sv[0]; bi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; w++) if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        __syncthreads();
        if (tid == 0) { val[out + r] = bv; idx[out + r] = bi; }
        #pragma unroll
        for (int i = 0; i < 8; i++) if (id[i] == bi) { v[i] = -3.4e38f; id[i] = 0xffffffffu; }
    }
}

// The path through the candidates: from the token ids[0] on, position j takes the candidate with
// the largest val + sum_r prev[token][r] z[j][r] next[candidate][r] and is the next one's token.
// ids[1 + j] = the choice, prob[j] = its share of the softmax over the candidates; score[j][i].
__device__ __forceinline__ void df_select(const float* val, const unsigned* idx, const float* z, const __half* prev,
    const __half* next, unsigned* ids, float* prob, float* score, unsigned M, unsigned k) {
    __shared__ float part[8][16]; __shared__ unsigned pick;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    // z[j][r] next[candidate][r] for the position ahead, loaded while this one is decided
    float ahead[16];
    auto load = [&](unsigned j) {
        const float zr = j < M ? z[(size_t)j * 256 + tid] : 0.f;
        #pragma unroll 4
        for (unsigned i = 0; i < 16; i++) ahead[i] = j < M && i < k ? zr * __half2float(next[(size_t)idx[j * k + i] * 256 + tid]) : 0.f;
    };
    unsigned token = ids[0];
    load(0);
    #pragma unroll 1
    for (unsigned j = 0; j < M; j++) {
        const float p = __half2float(prev[(size_t)token * 256 + tid]);
        #pragma unroll 1
        for (unsigned i = 0; i < 16; i += 4) {
            // four sums over the warp at once, sum c in the lanes with lane % 4 == c
            float a[4];
            #pragma unroll
            for (int c = 0; c < 4; c++) a[c] = p * ahead[i + c];
            const bool b0 = lane & 1u, b1 = lane & 2u;
            const float u = (b0 ? a[1] : a[0]) + __shfl_xor_sync(0xffffffffu, b0 ? a[0] : a[1], 1);
            const float w = (b0 ? a[3] : a[2]) + __shfl_xor_sync(0xffffffffu, b0 ? a[2] : a[3], 1);
            float x = (b1 ? w : u) + __shfl_xor_sync(0xffffffffu, b1 ? u : w, 2);
            x += __shfl_xor_sync(0xffffffffu, x, 4); x += __shfl_xor_sync(0xffffffffu, x, 8); x += __shfl_xor_sync(0xffffffffu, x, 16);
            if (lane < 4u) part[warp][i + lane] = x;
        }
        load(j + 1);
        __syncthreads();
        if (warp == 0) {
            // a lane a candidate
            float s = -3.4e38f;
            if (lane < k) {
                s = val[j * k + lane];
                #pragma unroll
                for (int w = 0; w < 8; w++) s += part[w][lane];
                score[j * k + lane] = s;
            }
            float best = s; unsigned at = lane;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float b = __shfl_xor_sync(0xffffffffu, best, o); const unsigned l = __shfl_xor_sync(0xffffffffu, at, o);
                if (b > best || (b == best && l < at)) { best = b; at = l; }
            }
            const float sum = warp_all_sum(lane < k ? expf(s - best) : 0.f);
            if (lane == at) pick = idx[j * k + at];
            if (lane == 0u) prob[j] = 1.f / sum;
        }
        __syncthreads();
        token = pick;
        if (tid == 0u) ids[1 + j] = token;
        __syncthreads();
    }
}
extern "C" __global__ void dflash_select(const float* val, const unsigned* idx, const float* z, const __half* prev,
    const __half* next, unsigned* ids, float* prob, float* score, unsigned M, unsigned k) { df_select(val, idx, z, prev, next, ids, prob, score, M, k); }
// The same for a block a sequence, `run` rows each, whose first rows have candidates that are not asked for.
extern "C" __global__ void dflash_select_slots(const float* val, const unsigned* idx, const float* z, const __half* prev,
    const __half* next, unsigned* ids, float* prob, float* score, unsigned run, unsigned k) {
    const size_t r = (size_t)blockIdx.x * run, r1 = r + 1;
    df_select(val + r1 * k, idx + r1 * k, z + r1 * 256, prev, next, ids + r, prob + r, score + r * k, run - 1u, k);
}
"#;

pub const NAMES: &[&str] = &["dflash_tap", "dflash_heads", "dflash_qkv", "dflash_conv", "dflash_norm", "dflash_conv_quant", "dflash_merge_quant", "dflash_top", "dflash_select",
    "dflash_heads_slots", "dflash_attn_slots", "dflash_tap_slots", "dflash_gather", "dflash_qkv_slots", "dflash_select_slots"];
