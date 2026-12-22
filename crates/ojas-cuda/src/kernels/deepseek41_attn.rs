//! The `deepseek41` attention kernels: partial rotary embedding with YaRN, row RMS norms,
//! batched matvecs, the shared-KV attention with per-head sinks over `[window | selected rows]`,
//! the compressor, the indexer score and an exact top-k, and the candidate-block helpers. The
//! CPU oracle is `ojas_cpu::cpu_ds41_attn`.
//!
//! Layouts: every vector is f32 unless named otherwise. The key/value cache is f16, one row of
//! `hd` per position (the ring, row `pos % cap`) or per compressed row. A token's visible
//! compressed rows are `0 .. (pos + 1) / ratio`; a selected row outside that range, or a negative
//! selection entry, is masked, so no mask tensor exists and none can go stale.
//!
//! Rotary parameters travel as 7 u32 words (float bit patterns, except `n_ctx_orig`):
//! `base, freq_scale, ext_factor, n_ctx_orig, beta_fast, beta_slow, attn_factor`.
//!
//! Every pointer precedes every scalar. Dispatch buffer offsets are in bytes.
pub const BODY: &str = r#"
#define DS41_MAX_KEYS 640u
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

__device__ __forceinline__ float ds41_f(unsigned b) { return __uint_as_float(b); }

// (cos, sin) of rotary pair i of n_dims at pos, magnitude scale included (ggml rope_yarn).
__device__ __forceinline__ void ds41_cs(unsigned i, unsigned pos, unsigned n_dims,
        unsigned base_b, unsigned fs_b, unsigned ext_b, unsigned nctx, unsigned bf_b,
        unsigned bs_b, unsigned af_b, float* c, float* s) {
    const float base = ds41_f(base_b), fscale = ds41_f(fs_b), ext = ds41_f(ext_b);
    float theta_extrap = (float)pos * powf(base, -2.0f * (float)i / (float)n_dims);
    float theta = fscale * theta_extrap;
    float mscale = ds41_f(af_b);
    if (ext != 0.0f) {
        const float PI = 3.14159265358979323846f;
        float lo = floorf((float)n_dims * logf((float)nctx / (ds41_f(bf_b) * 2.0f * PI)) / (2.0f * logf(base)));
        float hi = ceilf((float)n_dims * logf((float)nctx / (ds41_f(bs_b) * 2.0f * PI)) / (2.0f * logf(base)));
        lo = fmaxf(lo, 0.0f); hi = fminf(hi, (float)n_dims - 1.0f);
        float y = ((float)i - lo) / fmaxf(hi - lo, 0.001f);
        float ramp = (1.0f - fminf(fmaxf(y, 0.0f), 1.0f)) * ext;
        theta = theta * (1.0f - ramp) + theta_extrap * ramp;
        mscale *= 1.0f + 0.1f * logf(1.0f / fscale);
    }
    *c = cosf(theta) * mscale; *s = sinf(theta) * mscale;
}

// Rotate the last rope_dim entries (adjacent pairs) of n_items vectors of hd. Item i is at
// position pos[i / per_pos]. launch: 1-D over n_items * rope_dim / 2.
extern "C" __global__ void ds41_rope_tail(float* x, const unsigned* pos,
        unsigned hd, unsigned rope_dim, unsigned per_pos, unsigned n_items, unsigned inverse,
        unsigned base_b, unsigned fs_b, unsigned ext_b, unsigned nctx, unsigned bf_b,
        unsigned bs_b, unsigned af_b) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned half = rope_dim / 2u;
    if (gid >= (unsigned long long)n_items * half) return;
    unsigned item = (unsigned)(gid / half), i = (unsigned)(gid % half);
    float c, s;
    ds41_cs(i, pos[item / per_pos], rope_dim, base_b, fs_b, ext_b, nctx, bf_b, bs_b, af_b, &c, &s);
    if (inverse) s = -s;
    float* p = x + (unsigned long long)item * hd + (hd - rope_dim) + 2u * i;
    float x0 = p[0], x1 = p[1];
    p[0] = x0 * c - x1 * s; p[1] = x0 * s + x1 * c;
}

__device__ __forceinline__ float ds41_block_sum(float v, float* red) {
    v = warp_all_sum(v);
    const unsigned lane = threadIdx.x & 31u, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0u) red[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (unsigned i = 0; i < nw; ++i) t += red[i];
    return t;
}

// y[r][i] = x[r][i] * rsqrt(mean(x[r]^2) + eps) * w[i]; may run in place. grid = rows, block 256.
extern "C" __global__ void ds41_rmsnorm_rows(const float* x, const float* w, float* y,
        unsigned len, unsigned eps_b) {
    __shared__ float red[32];
    const float* xr = x + (unsigned long long)blockIdx.x * len;
    float* yr = y + (unsigned long long)blockIdx.x * len;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < len; i += blockDim.x) ss += xr[i] * xr[i];
    float tot = ds41_block_sum(ss, red);
    float inv = 1.0f / sqrtf(tot / (float)len + ds41_f(eps_b));
    for (unsigned i = threadIdx.x; i < len; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

// y[t * y_stride + r] = sum_c w[r * cols + c] * x[t * x_stride + c]. One warp per (t, r).
// launch: grid = ceil(n_tok * rows / 8), block 256.
extern "C" __global__ void ds41_matvec(const float* w, const float* x, float* y,
        unsigned rows, unsigned cols, unsigned n_tok, unsigned x_stride, unsigned y_stride) {
    unsigned long long wid = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned lane = threadIdx.x & 31u;
    if (wid >= (unsigned long long)n_tok * rows) return;
    unsigned t = (unsigned)(wid / rows), r = (unsigned)(wid % rows);
    const float* wr = w + (unsigned long long)r * cols;
    const float* xt = x + (unsigned long long)t * x_stride;
    float a = 0.0f;
    for (unsigned c = lane; c < cols; c += 32u) a += wr[c] * xt[c];
    a = warp_all_sum(a);
    if (lane == 0u) y[(unsigned long long)t * y_stride + r] = a;
}

extern "C" __global__ void ds41_copy_f32(const float* src, float* dst, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// Store row t of kv (f32) into the f16 ring at pos[t] % cap. launch: 1-D over n * hd.
extern "C" __global__ void ds41_ring_store(const float* kv, const unsigned* pos, __half* ring,
        unsigned hd, unsigned cap, unsigned n) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (unsigned long long)n * hd) return;
    unsigned t = (unsigned)(gid / hd), c = (unsigned)(gid % hd);
    ring[(unsigned long long)(pos[t] % cap) * hd + c] = __float2half(kv[gid]);
}

// Attention of one (token, head): keys = window rows then selected compressed rows, one shared
// f16 row per key (keys and values are the same vector), a sink logit in the denominator only,
// output rotated back by the query position. q is already rotated.
//   q   [T][H][hd] f32   pos [T]   ring f16 [cap][hd]   comp f16 [rows][hd]
//   sel [T][topk] i32 (ascending, -1 pads; ignored when topk == 0)   sinks [H]   out [T][H][hd]
// launch: grid = (T, H), block 128. Needs hd % 32 == 0, hd <= 512, window + topk <= 640.
extern "C" __global__ void ds41_attn(const float* q, const unsigned* pos, const __half* ring,
        const __half* comp, const int* sel, const float* sinks, float* out,
        unsigned hd, unsigned H, unsigned window, unsigned cap, unsigned ratio, unsigned topk,
        unsigned rope_dim, unsigned scale_b,
        unsigned base_b, unsigned fs_b, unsigned ext_b, unsigned nctx, unsigned bf_b,
        unsigned bs_b, unsigned af_b) {
    __shared__ float qs[512];
    __shared__ float lg[DS41_MAX_KEYS];
    __shared__ float os[512];
    __shared__ float red[32];
    const unsigned t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 31u, wp = tid >> 5;
    const unsigned p = pos[t];
    const unsigned ws = (p + 1u > window) ? p + 1u - window : 0u;
    const unsigned nw = p - ws + 1u;
    const unsigned nvis = ratio ? (p + 1u) / ratio : 0u;
    const unsigned nk = nw + topk;
    const float* qh = q + ((unsigned long long)t * H + h) * hd;
    for (unsigned c = tid; c < hd; c += blockDim.x) qs[c] = qh[c];
    __syncthreads();
    const float scale = ds41_f(scale_b);
    const unsigned per = hd / 32u;
    for (unsigned j = wp; j < nk; j += blockDim.x >> 5) {
        const __half* kr; bool ok = true;
        if (j < nw) kr = ring + (unsigned long long)((ws + j) % cap) * hd;
        else {
            int r = sel[(unsigned long long)t * topk + (j - nw)];
            ok = r >= 0 && (unsigned)r < nvis;
            kr = comp + (unsigned long long)(ok ? r : 0) * hd;
        }
        float a = 0.0f;
        if (ok) for (unsigned i = 0; i < per; ++i) a += qs[lane + 32u * i] * __half2float(kr[lane + 32u * i]);
        a = warp_all_sum(a);
        if (lane == 0u) lg[j] = ok ? a * scale : -INFINITY;
    }
    __syncthreads();
    // max (sink included)
    float m = sinks[h];
    for (unsigned j = tid; j < nk; j += blockDim.x) m = fmaxf(m, lg[j]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0u) red[wp] = m;
    __syncthreads();
    m = red[0];
    for (unsigned i = 1; i < (blockDim.x >> 5); ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    float z = 0.0f;
    for (unsigned j = tid; j < nk; j += blockDim.x) { float e = expf(lg[j] - m); lg[j] = e; z += e; }
    float zt = ds41_block_sum(z, red);
    zt += expf(sinks[h] - m);
    const float rz = 1.0f / zt;
    // o[c] = sum_j p_j k_j[c], fixed order over j
    for (unsigned c = tid; c < hd; c += blockDim.x) {
        float acc = 0.0f;
        for (unsigned j = 0; j < nk; ++j) {
            float e = lg[j];
            if (e == 0.0f) continue;
            const __half* kr;
            if (j < nw) kr = ring + (unsigned long long)((ws + j) % cap) * hd;
            else kr = comp + (unsigned long long)sel[(unsigned long long)t * topk + (j - nw)] * hd;
            acc += e * rz * __half2float(kr[c]);
        }
        os[c] = acc;
    }
    __syncthreads();
    float* oh = out + ((unsigned long long)t * H + h) * hd;
    const unsigned rstart = hd - rope_dim;
    for (unsigned c = tid; c < rstart; c += blockDim.x) oh[c] = os[c];
    for (unsigned i = tid; i < rope_dim / 2u; i += blockDim.x) {
        float c_, s_;
        ds41_cs(i, p, rope_dim, base_b, fs_b, ext_b, nctx, bf_b, bs_b, af_b, &c_, &s_);
        s_ = -s_;
        float x0 = os[rstart + 2u * i], x1 = os[rstart + 2u * i + 1u];
        oh[rstart + 2u * i] = x0 * c_ - x1 * s_; oh[rstart + 2u * i + 1u] = x0 * s_ + x1 * c_;
    }
}

// The compressor: one block per complete group. skv / sgate hold `ratio` consecutive token rows
// per group (sgate may be a dummy when has_gate == 0: zero scores). Per channel a softmax over
// the group weights the kv rows; comp = rmsnorm(.) * cnorm; ik = rmsnorm(ikw comp) * iknorm from
// the unrotated comp; both are rotated at position (g0 + g) * ratio and stored f16 at row g0 + g.
// launch: grid = n_groups, block 256. hd <= 512, idx_dim <= 128.
extern "C" __global__ void ds41_compress(const float* skv, const float* sgate, const float* cnorm,
        const float* ikw, const float* iknorm, __half* comp_out, __half* ik_out,
        unsigned hd, unsigned idx_dim, unsigned ratio, unsigned has_gate, unsigned g0,
        unsigned rope_dim, unsigned eps_b,
        unsigned base_b, unsigned fs_b, unsigned ext_b, unsigned nctx, unsigned bf_b,
        unsigned bs_b, unsigned af_b) {
    __shared__ float cs[512];
    __shared__ float ik[128];
    __shared__ float red[32];
    const unsigned g = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wp = tid >> 5;
    const unsigned row = g0 + g;
    const float eps = ds41_f(eps_b);
    float ss = 0.0f;
    for (unsigned ch = tid; ch < hd; ch += blockDim.x) {
        float m = -INFINITY;
        if (has_gate) for (unsigned r = 0; r < ratio; ++r) m = fmaxf(m, sgate[(unsigned long long)(g * ratio + r) * hd + ch]);
        else m = 0.0f;
        float z = 0.0f, acc = 0.0f;
        for (unsigned r = 0; r < ratio; ++r) {
            float sc = has_gate ? sgate[(unsigned long long)(g * ratio + r) * hd + ch] : 0.0f;
            float e = expf(sc - m);
            z += e; acc += e * skv[(unsigned long long)(g * ratio + r) * hd + ch];
        }
        // oracle order: sum of (e / z) * k
        float v = 0.0f;
        for (unsigned r = 0; r < ratio; ++r) {
            float sc = has_gate ? sgate[(unsigned long long)(g * ratio + r) * hd + ch] : 0.0f;
            v += (expf(sc - m) / z) * skv[(unsigned long long)(g * ratio + r) * hd + ch];
        }
        cs[ch] = v; ss += v * v;
    }
    float tot = ds41_block_sum(ss, red);
    float inv = 1.0f / sqrtf(tot / (float)hd + eps);
    for (unsigned ch = tid; ch < hd; ch += blockDim.x) cs[ch] = cs[ch] * inv * cnorm[ch];
    __syncthreads();
    for (unsigned r = wp; r < idx_dim; r += blockDim.x >> 5) {
        float a = 0.0f;
        for (unsigned c = lane; c < hd; c += 32u) a += ikw[(unsigned long long)r * hd + c] * cs[c];
        a = warp_all_sum(a);
        if (lane == 0u) ik[r] = a;
    }
    __syncthreads();
    float s2 = 0.0f;
    for (unsigned i = tid; i < idx_dim; i += blockDim.x) s2 += ik[i] * ik[i];
    float tot2 = ds41_block_sum(s2, red);
    float inv2 = 1.0f / sqrtf(tot2 / (float)idx_dim + eps);
    for (unsigned i = tid; i < idx_dim; i += blockDim.x) ik[i] = ik[i] * inv2 * iknorm[i];
    __syncthreads();
    const unsigned pos = row * ratio;
    for (unsigned i = tid; i < rope_dim / 2u; i += blockDim.x) {
        float c_, s_;
        ds41_cs(i, pos, rope_dim, base_b, fs_b, ext_b, nctx, bf_b, bs_b, af_b, &c_, &s_);
        unsigned a0 = hd - rope_dim + 2u * i;
        float x0 = cs[a0], x1 = cs[a0 + 1u];
        cs[a0] = x0 * c_ - x1 * s_; cs[a0 + 1u] = x0 * s_ + x1 * c_;
        unsigned b0 = idx_dim - rope_dim + 2u * i;
        x0 = ik[b0]; x1 = ik[b0 + 1u];
        ik[b0] = x0 * c_ - x1 * s_; ik[b0 + 1u] = x0 * s_ + x1 * c_;
    }
    __syncthreads();
    for (unsigned ch = tid; ch < hd; ch += blockDim.x) comp_out[(unsigned long long)row * hd + ch] = __float2half(cs[ch]);
    for (unsigned i = tid; i < idx_dim; i += blockDim.x) ik_out[(unsigned long long)row * idx_dim + i] = __float2half(ik[i]);
}

// scores[j] = sum_h relu(iq_h . ik_j) * (wh_h * scale) for the visible rows j < nvis of ONE
// query. iq [heads][idx_dim] f32, wh [heads] f32 (raw projection), ik f16 [rows][idx_dim].
// launch: grid = ceil(nvis / 128), block 128. heads * idx_dim <= 4096.
extern "C" __global__ void ds41_index_scores(const float* iq, const float* wh, const __half* ik,
        float* scores, unsigned nvis, unsigned heads, unsigned idx_dim, unsigned scale_b) {
    __shared__ float qs[4096];
    __shared__ float ws[64];
    for (unsigned i = threadIdx.x; i < heads * idx_dim; i += blockDim.x) qs[i] = iq[i];
    for (unsigned h = threadIdx.x; h < heads; h += blockDim.x) ws[h] = wh[h] * ds41_f(scale_b);
    __syncthreads();
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nvis) return;
    const __half* kr = ik + (unsigned long long)j * idx_dim;
    float s = 0.0f;
    for (unsigned h = 0; h < heads; ++h) {
        float d = 0.0f;
        for (unsigned c = 0; c < idx_dim; ++c) d += qs[h * idx_dim + c] * __half2float(kr[c]);
        s += fmaxf(d, 0.0f) * ws[h];
    }
    scores[j] = s;
}

__device__ __forceinline__ unsigned ds41_ord(float f) {
    unsigned b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Block-wide exclusive scan of one int per thread (blockDim 1024); returns the total in *tot.
__device__ int ds41_scan(int v, int* tot, int* wsum) {
    const unsigned lane = threadIdx.x & 31u, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= (unsigned)o) x += y; }
    if (lane == 31u) wsum[w] = x;
    __syncthreads();
    if (w == 0u) {
        int s = wsum[lane];
        int r = s;
        for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, r, o); if (lane >= (unsigned)o) r += y; }
        wsum[lane] = r - s;           // exclusive per-warp offsets
        if (lane == 31u) *tot = r;
    }
    __syncthreads();
    int ex = x - v + wsum[w];
    __syncthreads();
    return ex;
}

// Exact top-k of scores[0..n): the k highest, ties to the lower index, -inf and NaN never
// chosen; written ascending by index and padded with -1 up to k. One block of 1024 threads;
// no memory beyond scores and out. Radix select on the order-preserving key (4 passes of 8 bits).
extern "C" __global__ void ds41_topk(const float* scores, int* out, unsigned n, unsigned k) {
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_mask, s_remain, s_nvalid;
    __shared__ int wsum[32], tot_a, tot_b, s_out;
    const unsigned tid = threadIdx.x;
    if (tid == 0u) s_nvalid = 0u;
    __syncthreads();
    unsigned cnt = 0;
    for (unsigned i = tid; i < n; i += 1024u) cnt += (scores[i] > -INFINITY) ? 1u : 0u;
    atomicAdd(&s_nvalid, cnt);
    __syncthreads();
    const unsigned kk = min(k, s_nvalid);
    if (kk == 0u) { for (unsigned i = tid; i < k; i += 1024u) out[i] = -1; return; }
    if (tid == 0u) { s_prefix = 0u; s_mask = 0u; s_remain = kk; }
    for (int pass = 0; pass < 4; ++pass) {
        const unsigned shift = 24u - 8u * pass;
        for (unsigned i = tid; i < 256u; i += 1024u) hist[i] = 0u;
        __syncthreads();
        const unsigned prefix = s_prefix, mask = s_mask;
        for (unsigned i = tid; i < n; i += 1024u) {
            float f = scores[i];
            if (!(f > -INFINITY)) continue;
            unsigned o = ds41_ord(f);
            if ((o & mask) == prefix) atomicAdd(&hist[(o >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0u) {
            unsigned cum = 0u, rem = s_remain; int b = 255;
            for (; b > 0; --b) { if (cum + hist[b] >= rem) break; cum += hist[b]; }
            s_remain = rem - cum;
            s_prefix = prefix | ((unsigned)b << shift);
            s_mask = mask | (255u << shift);
        }
        __syncthreads();
    }
    const unsigned thr = s_prefix, need_eq = s_remain;
    if (tid == 0u) s_out = 0;
    __syncthreads();
    int eq_before = 0;
    for (unsigned base = 0; base < n; base += 1024u) {
        unsigned i = base + tid;
        bool gt = false, eq = false;
        if (i < n) {
            float f = scores[i];
            if (f > -INFINITY) { unsigned o = ds41_ord(f); gt = o > thr; eq = o == thr; }
        }
        int eq_ex = ds41_scan(eq ? 1 : 0, &tot_a, wsum);
        bool take = gt || (eq && (unsigned)(eq_before + eq_ex) < need_eq);
        int ex = ds41_scan(take ? 1 : 0, &tot_b, wsum);
        if (take) out[s_out + ex] = (int)i;
        __syncthreads();
        if (tid == 0u) s_out += tot_b;
        eq_before += tot_a;
        __syncthreads();
    }
    for (unsigned i = (unsigned)s_out + tid; i < k; i += 1024u) out[i] = -1;
}

// bmax[b] = max of scores in block b of `block` rows; the block holding the newest row (n - 1)
// gets +1e30 so selection always keeps it. launch: 1-D over n_blocks.
extern "C" __global__ void ds41_pool_blocks(const float* scores, float* bmax,
        unsigned n, unsigned block, unsigned n_blocks) {
    unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    float m = -INFINITY;
    for (unsigned j = b * block; j < min(n, (b + 1u) * block); ++j) m = fmaxf(m, scores[j]);
    if (b == (n - 1u) / block) m += 1e30f;
    bmax[b] = m;
}

// scores[j] = -inf unless block j / block is among the ascending candidate blocks (-1 pads).
// launch: 1-D over n.
extern "C" __global__ void ds41_mask_blocks(float* scores, const int* cand,
        unsigned n, unsigned block, unsigned n_cand) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    int want = (int)(j / block);
    unsigned lo = 0u, hi = n_cand;
    while (lo < hi) {
        unsigned mid = (lo + hi) >> 1;
        int c = cand[mid]; if (c < 0) c = 0x7fffffff;
        if (c < want) lo = mid + 1u; else hi = mid;
    }
    bool found = lo < n_cand && cand[lo] == want;
    if (!found) scores[j] = -INFINITY;
}
"#;

pub const NAMES: &[&str] = &[
    "ds41_rope_tail", "ds41_rmsnorm_rows", "ds41_matvec", "ds41_copy_f32", "ds41_ring_store",
    "ds41_attn", "ds41_compress", "ds41_index_scores", "ds41_topk", "ds41_pool_blocks",
    "ds41_mask_blocks",
];
