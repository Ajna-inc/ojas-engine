//! Kernels of the DFlash 2 draft model (`crate::qwen35`, `qwen35_dflash.rs`); the algorithm is in
//! the design note. Its matmuls are the planar ones of `pq_few`, its attention
//! `q35_attn_128_h`.
//!
//! | entry           | buffers                                   | scalars                                       | launch |
//! |-----------------|-------------------------------------------|-----------------------------------------------|--------|
//! | `dflash_tap`    | x, ring, ctl                              | d, M, tap, taps, ring rows                    | 1-D over M * d |
//! | `dflash_heads`  | src, w, ctl, dst(f32), cache(half)        | M, width, col, heads, hd, theta, eps, flags | `[ceil(M * heads / 4)]`, 128 |
//! | `dflash_conv`   | x, e, base, y                             | d, group, M, side, accum                      | 1-D over M * d |
//! | `dflash_top`    | logits, ids, val, idx                     | N, ldn, k, given                              | `[ceil(N / 2048), M]`, 256 |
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

// Two taps over the rows of a block, the kernel of each being base[side][tap][c] plus what the row
// projected for the channel's group: y[t][c] (+)= sum_o (base + e[t][side][o][c / group]) x[t - o][c].
// `run`: rows of a block, where the M rows are those of several.
__device__ __forceinline__ void df_conv(const float* x, const float* e, const float* base, float* y,
    unsigned d, unsigned group, unsigned M, unsigned side, unsigned accum, unsigned run) {
    const unsigned groups = d / group;
    for (unsigned g = blockIdx.x * blockDim.x + threadIdx.x; g < M * d; g += gridDim.x * blockDim.x) {
        const unsigned t = g / d, c = g % d;
        const float* et = e + (t * 4u + side * 2u) * groups + c / group;
        const float* b = base + side * 2u * d + c;
        float v = (b[0] + et[0]) * x[g];
        if (t % run) v += (b[d] + et[groups]) * x[g - d];
        y[g] = accum ? y[g] + v : v;
    }
}
extern "C" __global__ void dflash_conv(const float* x, const float* e, const float* base, float* y,
    unsigned d, unsigned group, unsigned M, unsigned side, unsigned accum) { df_conv(x, e, base, y, d, group, M, side, accum, M); }
extern "C" __global__ void dflash_conv_slots(const float* x, const float* e, const float* base, float* y,
    unsigned d, unsigned group, unsigned M, unsigned side, unsigned accum, unsigned run) { df_conv(x, e, base, y, d, group, M, side, accum, run); }

// The k largest of a piece of 2048 values, largest first (the lower index among equals), to
// val/idx[row * pieces + piece][k]. `given`: the values' indices are in ids, else their columns:
// a second launch over the first one's answers gives the k largest of the row.
extern "C" __global__ void dflash_top(const float* logits, const unsigned* ids, float* val, unsigned* idx,
    unsigned N, unsigned ldn, unsigned k, unsigned given) {
    __shared__ float sv[8]; __shared__ unsigned si[8];
    const unsigned tid = threadIdx.x, row = blockIdx.y, first = blockIdx.x * 2048u;
    float v[8]; unsigned id[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned c = first + tid + 256u * i;
        const size_t at = (size_t)row * ldn + c;
        v[i] = c < N ? logits[at] : -3.4e38f;
        id[i] = c < N ? (given ? ids[at] : c) : 0xffffffffu;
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
    unsigned token = ids[0];
    for (unsigned j = 0; j < M; j++) {
        const float pz = __half2float(prev[(size_t)token * 256 + tid]) * z[(size_t)j * 256 + tid];
        #pragma unroll
        for (unsigned i = 0; i < 16; i++) {
            float s = 0.f;
            if (i < k) s = warp_all_sum(pz * __half2float(next[(size_t)idx[j * k + i] * 256 + tid]));
            if (lane == 0) part[warp][i] = s;
        }
        __syncthreads();
        if (tid == 0) {
            float s[16], best = -3.4e38f, sum = 0.f; unsigned at = 0;
            for (unsigned i = 0; i < k; i++) {
                s[i] = val[j * k + i];
                #pragma unroll
                for (int w = 0; w < 8; w++) s[i] += part[w][i];
                score[j * k + i] = s[i];
                if (s[i] > best) { best = s[i]; at = i; }
            }
            for (unsigned i = 0; i < k; i++) sum += expf(s[i] - best);
            pick = idx[j * k + at];
            ids[1 + j] = pick; prob[j] = 1.f / sum;
        }
        __syncthreads();
        token = pick;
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

pub const NAMES: &[&str] = &["dflash_tap", "dflash_heads", "dflash_conv", "dflash_top", "dflash_select",
    "dflash_heads_slots", "dflash_attn_slots", "dflash_tap_slots", "dflash_gather", "dflash_conv_slots", "dflash_select_slots"];
