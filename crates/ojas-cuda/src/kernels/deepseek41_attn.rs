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

// (cos, sin) of rotary pair i of n_dims at pos, magnitude scale included (YaRN rotary, as the oracle).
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

// One KV row of 512 values as int8 with an f16 scale per group of 64: 528 bytes (512 values, then
// 8 scales). Called by a whole block of 256 threads (8 warps, one group each); `v` is 512 floats.
// The scale is rounded to f16 before the division so the stored scale is the one used.
__device__ void ds41_q8_row(const float* v, unsigned char* dst) {
    const unsigned lane = threadIdx.x & 31u, g = threadIdx.x >> 5;
    if (g < 8u) {
        float a = v[g * 64u + lane * 2u], b = v[g * 64u + lane * 2u + 1u];
        float m = fmaxf(fabsf(a), fabsf(b));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        __half sh = __float2half(m / 127.0f);
        float sc = __half2float(sh);
        float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        int qa = max(-127, min(127, __float2int_rn(a * inv)));
        int qb = max(-127, min(127, __float2int_rn(b * inv)));
        dst[g * 64u + lane * 2u] = (unsigned char)(signed char)qa;
        dst[g * 64u + lane * 2u + 1u] = (unsigned char)(signed char)qb;
        if (lane == 0u) ((__half*)(dst + 512))[g] = sh;
    }
}

// The compressor: one block per complete group. skv / sgate hold `ratio` consecutive token rows
// per group (sgate may be a dummy when has_gate == 0: zero scores). Per channel a softmax over
// the group weights the kv rows; comp = rmsnorm(.) * cnorm; ik = rmsnorm(ikw comp) * iknorm from
// the unrotated comp; both are rotated at position (g0 + g) * ratio and stored f16 at row g0 + g.
// launch: grid = n_groups, block 256. hd <= 512, idx_dim <= 128.
extern "C" __global__ void ds41_compress(const float* skv, const float* sgate, const float* cnorm,
        const float* ikw, const float* iknorm, unsigned char* comp_out, __half* ik_out,
        unsigned hd, unsigned idx_dim, unsigned ratio, unsigned has_gate, unsigned g0,
        unsigned rope_dim, unsigned eps_b,
        unsigned base_b, unsigned fs_b, unsigned ext_b, unsigned nctx, unsigned bf_b,
        unsigned bs_b, unsigned af_b, unsigned q8) {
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
    if (q8) ds41_q8_row(cs, comp_out + (unsigned long long)row * 528u);
    else for (unsigned ch = tid; ch < hd; ch += blockDim.x) ((__half*)comp_out)[(unsigned long long)row * hd + ch] = __float2half(cs[ch]);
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
__device__ void ds41_topk_body(const float* scores, int* out, unsigned n, unsigned k) {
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
    // Compaction without block-wide scans: warp w owns a contiguous range of the scores, counts its
    // elements above and at the threshold, one small prefix over the 32 warps follows, and each
    // warp then writes its picks in index order with ballot ranks. Ties at the threshold go to the
    // lower index because the warps (and the lanes within a warp) are in index order.
    __shared__ unsigned w_gt[32], w_eq[32], w_eqp[32], w_off[32], s_total;
    const unsigned lane = tid & 31u, wp = tid >> 5;
    const unsigned span = (((n + 31u) / 32u) + 31u) & ~31u;
    const unsigned lo = min(n, wp * span), hi = min(n, lo + span);
    unsigned cgt = 0u, ceq = 0u;
    for (unsigned base = lo; base < hi; base += 32u) {
        unsigned i = base + lane;
        bool gt = false, eq = false;
        if (i < hi) { float f = scores[i]; if (f > -INFINITY) { unsigned o = ds41_ord(f); gt = o > thr; eq = o == thr; } }
        cgt += __popc(__ballot_sync(0xffffffffu, gt));
        ceq += __popc(__ballot_sync(0xffffffffu, eq));
    }
    if (lane == 0u) { w_gt[wp] = cgt; w_eq[wp] = ceq; }
    __syncthreads();
    if (tid == 0u) {
        unsigned eqp = 0u, tkp = 0u;
        for (int w = 0; w < 32; ++w) {
            w_eqp[w] = eqp; w_off[w] = tkp;
            unsigned room = need_eq > eqp ? need_eq - eqp : 0u;
            tkp += w_gt[w] + min(w_eq[w], room);
            eqp += w_eq[w];
        }
        s_total = tkp;
    }
    __syncthreads();
    unsigned eq_run = w_eqp[wp], take_run = w_off[wp];
    for (unsigned base = lo; base < hi; base += 32u) {
        unsigned i = base + lane;
        bool gt = false, eq = false;
        if (i < hi) { float f = scores[i]; if (f > -INFINITY) { unsigned o = ds41_ord(f); gt = o > thr; eq = o == thr; } }
        const unsigned lt = (1u << lane) - 1u;
        unsigned eqm = __ballot_sync(0xffffffffu, eq);
        bool take = gt || (eq && eq_run + __popc(eqm & lt) < need_eq);
        unsigned tm = __ballot_sync(0xffffffffu, take);
        if (take) out[take_run + __popc(tm & lt)] = (int)i;
        eq_run += __popc(eqm);
        take_run += __popc(tm);
    }
    for (unsigned i = s_total + tid; i < k; i += 1024u) out[i] = -1;
}

extern "C" __global__ void ds41_topk(const float* scores, int* out, unsigned n, unsigned k) {
    ds41_topk_body(scores, out, n, k);
}

// Batched: block t selects for token t0 + t from scores[t * stride ..]. The token's visible rows
// are min((p0 + t0 + t + 1) / ratio, rows_avail); with bs > 1 the entries are block maxima of bs
// rows each (ceil(visible / bs) of them). out is [..][k], token t0 + t at row t0 + t.
extern "C" __global__ void ds41_topk_rows(const float* scores, int* out, unsigned stride,
        unsigned p0, unsigned ratio, unsigned rows_avail, unsigned bs, unsigned k, unsigned t0) {
    const unsigned t = blockIdx.x;
    unsigned nvis = min((p0 + t0 + t + 1u) / ratio, rows_avail);
    unsigned n = bs > 1u ? (nvis + bs - 1u) / bs : nvis;
    ds41_topk_body(scores + (unsigned long long)t * stride, out + (unsigned long long)(t0 + t) * k, n, k);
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

// ---------------------------------------------------------------------------------------------
// Tensor-core attention for head width 512: partial pass + merge.
//
// All heads of a token read the same keys (one KV head), so a block takes 16 heads of one token
// and a slice of that token's key list: window rows then selected compressed rows. Keys go
// through shared memory 16 at a time: S = Q K^T (the 512-long reduction is split over the 8 warps
// and summed through shared memory), an online softmax per head, then O += P V with each warp
// owning 64 of the 512 output columns. Keys and values are the same f16 (or int8) row, read once.
// A split writes its unnormalised O and its (max, sum); the merge adds the sink, normalises,
// and rotates the tail back.
// ---------------------------------------------------------------------------------------------
#define DA_LD 520u

__device__ __forceinline__ unsigned ds41_smem(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ds41_ldm4(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ds41_ldm4t(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ds41_mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// q [T][H][512] f32 (rotated), pos [T], ring / comp: f16 rows of 1024 bytes or int8 rows of 528
// bytes (q8 != 0), sel [T][topk] i32 (ascending, -1 pads). Partial results for split s of token t:
// opart[((t * nsplit + s) * H + h) * 512 ..], mpart / lpart[(t * nsplit + s) * H + h].
// launch: grid (ceil(H / 16), T, nsplit), block 256.
extern "C" __global__ void __launch_bounds__(256, 2) ds41_attn_tc(const float* q, const unsigned* pos,
        const unsigned char* ring, const unsigned char* comp, const int* sel,
        float* opart, float* mpart, float* lpart,
        unsigned H, unsigned window, unsigned cap, unsigned ratio, unsigned topk,
        unsigned scale_b, unsigned nsplit, unsigned q8) {
    __shared__ __align__(16) __half qs[16 * DA_LD];
    __shared__ __align__(16) __half ks[16 * DA_LD];
    __shared__ float sp[8 * 16 * 16];
    __shared__ __align__(16) __half ps[16 * 24];
    __shared__ float alpha_s[16];
    __shared__ int kvalid[16];
    const unsigned tid = threadIdx.x, lane = tid & 31u, w = tid >> 5;
    const unsigned hg = blockIdx.x, t = blockIdx.y, sp_i = blockIdx.z;
    const unsigned p = pos[t];
    const unsigned ws = (p + 1u > window) ? p + 1u - window : 0u;
    const unsigned nw = p - ws + 1u;
    const unsigned nvis = ratio ? (p + 1u) / ratio : 0u;
    const unsigned nk = nw + topk;
    const unsigned rb = q8 ? 528u : 1024u;
    const unsigned per = (((nk + nsplit - 1u) / nsplit) + 15u) & ~15u;
    const unsigned j0 = min(nk, sp_i * per), j1 = min(nk, j0 + per);
    const float scale = ds41_f(scale_b);

    // Q (16 heads of this group) as f16
    for (unsigned i = tid; i < 16u * 512u; i += 256u) {
        unsigned r = i >> 9, c = i & 511u, h = hg * 16u + r;
        float v = h < H ? q[((unsigned long long)t * H + h) * 512u + c] : 0.0f;
        qs[r * DA_LD + c] = __float2half(v);
    }

    // tile loader: thread = (row rr = tid / 16, seg = tid % 16)
    const unsigned rr = tid >> 4, seg = tid & 15u;
    uint4 pre[4];
    float pre_sc[2];
    bool pre_ok = false;
    auto fetch = [&](unsigned kt) {
        unsigned j = kt + rr;
        const unsigned char* kr = nullptr;
        if (j < j1) {
            if (j < nw) kr = ring + (unsigned long long)((ws + j) % cap) * rb;
            else {
                int r = sel[(unsigned long long)t * topk + (j - nw)];
                if (r >= 0 && (unsigned)r < nvis) kr = comp + (unsigned long long)r * rb;
            }
        }
        pre_ok = kr != nullptr;
        if (kr) {
            if (q8) {
                pre[0] = *(const uint4*)(kr + (unsigned long long)seg * 16u);
                pre[1] = *(const uint4*)(kr + (unsigned long long)(seg + 16u) * 16u);
                pre_sc[0] = __half2float(((const __half*)(kr + 512))[seg >> 2]);
                pre_sc[1] = __half2float(((const __half*)(kr + 512))[(seg + 16u) >> 2]);
            } else {
                for (int i = 0; i < 4; ++i) pre[i] = *(const uint4*)(kr + (unsigned long long)(seg + 16u * i) * 16u);
            }
        }
    };
    auto store_tile = [&]() {
        __half* dst = ks + rr * DA_LD;
        if (!pre_ok) {
            uint4 z = make_uint4(0, 0, 0, 0);
            if (q8) { for (int i = 0; i < 2; ++i) { *(uint4*)(dst + (seg + 16u * i) * 16u) = z; *(uint4*)(dst + (seg + 16u * i) * 16u + 8) = z; } }
            else for (int i = 0; i < 4; ++i) *(uint4*)(dst + (seg + 16u * i) * 8u) = z;
        } else if (q8) {
            for (int i = 0; i < 2; ++i) {
                const signed char* b = (const signed char*)&pre[i];
                __half hv[16];
                for (int e = 0; e < 16; ++e) hv[e] = __float2half((float)b[e] * pre_sc[i]);
                *(uint4*)(dst + (seg + 16u * i) * 16u) = *(const uint4*)&hv[0];
                *(uint4*)(dst + (seg + 16u * i) * 16u + 8) = *(const uint4*)&hv[8];
            }
        } else {
            for (int i = 0; i < 4; ++i) *(uint4*)(dst + (seg + 16u * i) * 8u) = pre[i];
        }
        if (seg == 0u) kvalid[rr] = pre_ok ? 1 : 0;
    };

    float m_run = -INFINITY, l_run = 0.0f;       // softmax state of head (tid >> 4)
    float acc[8][4];
    for (int i = 0; i < 8; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f; }
    const unsigned head_s = tid >> 4, key_s = tid & 15u;
    const unsigned g = lane >> 2, c2 = (lane & 3u) * 2u;

    if (j0 < j1) fetch(j0);
    for (unsigned kt = j0; kt < j1; kt += 16u) {
        store_tile();
        __syncthreads();
        if (kt + 16u < j1) fetch(kt + 16u);
        // S partial over this warp's 64-wide slice of the 512 reduction
        float sc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        for (unsigned ks_i = 0; ks_i < 4u; ++ks_i) {
            const unsigned kb = w * 64u + ks_i * 16u;
            unsigned a[4], b[4];
            ds41_ldm4(a, ds41_smem(qs + ((lane & 7u) + ((lane >> 3) & 1u) * 8u) * DA_LD + kb + ((lane >> 4) & 1u) * 8u));
            ds41_ldm4(b, ds41_smem(ks + ((lane & 7u) + ((lane >> 4) & 1u) * 8u) * DA_LD + kb + ((lane >> 3) & 1u) * 8u));
            ds41_mma(sc[0], a, b[0], b[1]);
            ds41_mma(sc[1], a, b[2], b[3]);
        }
        for (int nt = 0; nt < 2; ++nt) {
            float* d = sp + (w * 16u + g) * 16u + nt * 8u + c2;
            d[0] = sc[nt][0]; d[1] = sc[nt][1];
            d = sp + (w * 16u + g + 8u) * 16u + nt * 8u + c2;
            d[0] = sc[nt][2]; d[1] = sc[nt][3];
        }
        __syncthreads();
        // online softmax: thread (head_s, key_s)
        float s = 0.0f;
        for (unsigned ww = 0; ww < 8u; ++ww) s += sp[(ww * 16u + head_s) * 16u + key_s];
        s = (kvalid[key_s] && kt + key_s < j1) ? s * scale : -INFINITY;
        float mx = s;
        for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float m_new = fmaxf(m_run, mx);
        float pv, al;
        if (m_new == -INFINITY) { pv = 0.0f; al = 1.0f; }
        else { pv = expf(s - m_new); al = expf(m_run - m_new); }
        float ps_sum = pv;
        for (int o = 8; o > 0; o >>= 1) ps_sum += __shfl_xor_sync(0xffffffffu, ps_sum, o);
        l_run = l_run * al + ps_sum;
        m_run = m_new;
        ps[head_s * 24u + key_s] = __float2half(pv);
        if (key_s == 0u) alpha_s[head_s] = al;
        __syncthreads();
        // O += P V on this warp's 64 columns
        const float a0 = alpha_s[g], a1 = alpha_s[g + 8u];
        for (int i = 0; i < 8; ++i) { acc[i][0] *= a0; acc[i][1] *= a0; acc[i][2] *= a1; acc[i][3] *= a1; }
        unsigned pa[4];
        ds41_ldm4(pa, ds41_smem(ps + ((lane & 7u) + ((lane >> 3) & 1u) * 8u) * 24u + ((lane >> 4) & 1u) * 8u));
        for (unsigned j = 0; j < 4u; ++j) {
            unsigned b[4];
            ds41_ldm4t(b, ds41_smem(ks + ((lane & 7u) + ((lane >> 3) & 1u) * 8u) * DA_LD + w * 64u + j * 16u + ((lane >> 4) & 1u) * 8u));
            ds41_mma(acc[2 * j], pa, b[0], b[1]);
            ds41_mma(acc[2 * j + 1], pa, b[2], b[3]);
        }
        __syncthreads();
    }
    // write the partial
    const unsigned long long slot = ((unsigned long long)t * nsplit + sp_i) * H;
    for (int half_ = 0; half_ < 2; ++half_) {
        unsigned h = hg * 16u + g + half_ * 8u;
        if (h < H) {
            float* o = opart + (slot + h) * 512u + w * 64u + c2;
            for (int i = 0; i < 8; ++i) *(float2*)(o + i * 8) = make_float2(acc[i][half_ * 2], acc[i][half_ * 2 + 1]);
        }
    }
    if (key_s == 0u) {
        unsigned h = hg * 16u + head_s;
        if (h < H) { mpart[slot + h] = m_run; lpart[slot + h] = l_run; }
    }
}

// out[t][h] = (sum_s e^(m_s - M) O_s) / (e^(sink - M) + sum_s e^(m_s - M) l_s), M the maximum of
// the sink and every m_s; the last rope_dim entries rotate back by the token's position.
// launch: grid (T, H), block 256 (two columns per thread, hd = 512).
extern "C" __global__ void ds41_attn_merge(const float* opart, const float* mpart, const float* lpart,
        const unsigned* pos, const float* sinks, float* out,
        unsigned H, unsigned nsplit, unsigned rope_dim,
        unsigned base_b, unsigned fs_b, unsigned ext_b, unsigned nctx, unsigned bf_b,
        unsigned bs_b, unsigned af_b) {
    const unsigned t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const float sink = sinks[h];
    float M = sink;
    for (unsigned s = 0; s < nsplit; ++s) M = fmaxf(M, mpart[((unsigned long long)t * nsplit + s) * H + h]);
    float Z = expf(sink - M), a0 = 0.0f, a1 = 0.0f;
    for (unsigned s = 0; s < nsplit; ++s) {
        unsigned long long slot = ((unsigned long long)t * nsplit + s) * H + h;
        float ms = mpart[slot];
        float e = ms == -INFINITY ? 0.0f : expf(ms - M);
        Z += e * lpart[slot];
        float2 o = *(const float2*)(opart + slot * 512u + 2u * i);
        a0 += e * o.x; a1 += e * o.y;
    }
    a0 /= Z; a1 /= Z;
    const unsigned rstart = 512u - rope_dim;
    if (2u * i >= rstart) {
        float c_, s_;
        ds41_cs(i - rstart / 2u, pos[t], rope_dim, base_b, fs_b, ext_b, nctx, bf_b, bs_b, af_b, &c_, &s_);
        s_ = -s_;
        float x0 = a0, x1 = a1;
        a0 = x0 * c_ - x1 * s_; a1 = x0 * s_ + x1 * c_;
    }
    *(float2*)(out + ((unsigned long long)t * H + h) * 512u + 2u * i) = make_float2(a0, a1);
}

// Store row t of kv (f32 [n][512]) into the int8 ring at pos[t] % cap. launch: grid n, block 256.
extern "C" __global__ void ds41_ring_store_q8(const float* kv, const unsigned* pos, unsigned char* ring,
        unsigned cap, unsigned n) {
    __shared__ float row[512];
    const unsigned t = blockIdx.x;
    for (unsigned c = threadIdx.x; c < 512u; c += blockDim.x) row[c] = kv[(unsigned long long)t * 512u + c];
    __syncthreads();
    ds41_q8_row(row, ring + (unsigned long long)(pos[t] % cap) * 528u);
}

// dst[g][t][c] = src[t][g][c] (to_groups != 0) or the reverse; [n][G][per] <-> [G][n][per].
extern "C" __global__ void ds41_regroup(const float* src, float* dst, unsigned n, unsigned G,
        unsigned per, unsigned to_groups) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)n * G * per) return;
    unsigned c = (unsigned)(i % per);
    unsigned long long r = i / per;
    if (to_groups) { unsigned g = (unsigned)(r % G), t = (unsigned)(r / G); dst[((unsigned long long)g * n + t) * per + c] = src[i]; }
    else { unsigned t = (unsigned)(r % n), g = (unsigned)(r / n); dst[((unsigned long long)t * G + g) * per + c] = src[i]; }
}

// Batched index scores: token t0 + blockIdx.y of the chunk, rows blockIdx.x * 128 + tid. Rows at
// or past the token's visible count are not written. With cand != null (per-token ascending block
// list, -1 pads, `n_cand` wide) rows outside those blocks of `cblock` rows score -inf.
// iq [n][heads][idx_dim] f32, wh [n][heads] f32 (raw projection), ik f16 [rows][idx_dim],
// scores [Tq][stride]. launch: grid (ceil(max_rows / 128), Tq), block 128. heads * idx_dim <= 4096.
extern "C" __global__ void ds41_index_scores_b(const float* iq, const float* wh, const __half* ik,
        const int* cand, float* scores,
        unsigned heads, unsigned idx_dim, unsigned scale_b, unsigned stride,
        unsigned p0, unsigned ratio, unsigned rows_avail, unsigned t0, unsigned n_cand, unsigned cblock, unsigned use_cand) {
    __shared__ float qs[4096];
    __shared__ float ws[64];
    const unsigned tt = t0 + blockIdx.y;
    const unsigned nvis = min((p0 + tt + 1u) / ratio, rows_avail);
    if (blockIdx.x * 128u >= nvis) return;
    for (unsigned i = threadIdx.x; i < heads * idx_dim; i += blockDim.x) qs[i] = iq[(unsigned long long)tt * heads * idx_dim + i];
    for (unsigned h = threadIdx.x; h < heads; h += blockDim.x) ws[h] = wh[(unsigned long long)tt * heads + h] * ds41_f(scale_b);
    __syncthreads();
    unsigned j = blockIdx.x * 128u + threadIdx.x;
    if (j >= nvis) return;
    float* out = scores + (unsigned long long)blockIdx.y * stride;
    if (use_cand) {
        int want = (int)(j / cblock);
        const int* cl = cand + (unsigned long long)tt * n_cand;
        unsigned lo = 0u, hi = n_cand;
        while (lo < hi) {
            unsigned mid = (lo + hi) >> 1;
            int c = cl[mid]; if (c < 0) c = 0x7fffffff;
            if (c < want) lo = mid + 1u; else hi = mid;
        }
        if (!(lo < n_cand && cl[lo] == want)) { out[j] = -INFINITY; return; }
    }
    const uint4* kr = (const uint4*)(ik + (unsigned long long)j * idx_dim);
    float s = 0.0f;
    for (unsigned h = 0; h < heads; ++h) {
        float d = 0.0f;
        for (unsigned c8 = 0; c8 < idx_dim / 8u; ++c8) {
            uint4 raw = kr[c8];
            const __half* hv = (const __half*)&raw;
            for (int e = 0; e < 8; ++e) d += qs[h * idx_dim + c8 * 8u + e] * __half2float(hv[e]);
        }
        s += fmaxf(d, 0.0f) * ws[h];
    }
    out[j] = s;
}

// Batched block maxima of the chunk's scores: bmax[t * bstride + b]; the block holding the newest
// visible row of the token gets +1e30. launch: grid (ceil(max_blocks / 128), Tq), block 128.
extern "C" __global__ void ds41_pool_blocks_b(const float* scores, float* bmax, unsigned stride, unsigned bstride,
        unsigned block, unsigned p0, unsigned ratio, unsigned rows_avail, unsigned t0) {
    const unsigned tt = t0 + blockIdx.y;
    const unsigned n = min((p0 + tt + 1u) / ratio, rows_avail);
    const unsigned nb = (n + block - 1u) / block;
    unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float* sc = scores + (unsigned long long)blockIdx.y * stride;
    float m = -INFINITY;
    for (unsigned j = b * block; j < min(n, (b + 1u) * block); ++j) m = fmaxf(m, sc[j]);
    if (b == (n - 1u) / block) m += 1e30f;
    bmax[(unsigned long long)blockIdx.y * bstride + b] = m;
}

// Index queries as mma A fragments, f16: out[((tile * heads + h) * KS + ks) * 32 + lane] holds the
// four registers of lane `lane` for the 16 tokens of `tile`, head h, k-step ks (16 of the idx_dim
// values). iq is [n][heads][idx_dim] f32; tokens past n repeat the last one.
// launch: grid (ceil(n / 16), heads), block 256 (one k-step per warp, looping if idx_dim > 128).
extern "C" __global__ void ds41_iq_frag(const float* iq, uint4* out, unsigned n, unsigned heads, unsigned idx_dim) {
    const unsigned tile = blockIdx.x, h = blockIdx.y, lane = threadIdx.x & 31u;
    const unsigned KS = idx_dim / 16u;
    const unsigned g = lane >> 2, c2 = (lane & 3u) * 2u;
    const unsigned t0 = min(tile * 16u + g, n - 1u), t1 = min(tile * 16u + g + 8u, n - 1u);
    for (unsigned ks = threadIdx.x >> 5; ks < KS; ks += 8u) {
        const float* r0 = iq + ((unsigned long long)t0 * heads + h) * idx_dim + ks * 16u;
        const float* r1 = iq + ((unsigned long long)t1 * heads + h) * idx_dim + ks * 16u;
        __half2 a0 = __floats2half2_rn(r0[c2], r0[c2 + 1u]);
        __half2 a1 = __floats2half2_rn(r1[c2], r1[c2 + 1u]);
        __half2 a2 = __floats2half2_rn(r0[c2 + 8u], r0[c2 + 9u]);
        __half2 a3 = __floats2half2_rn(r1[c2 + 8u], r1[c2 + 9u]);
        uint4 v;
        v.x = *(unsigned*)&a0; v.y = *(unsigned*)&a1; v.z = *(unsigned*)&a2; v.w = *(unsigned*)&a3;
        out[((unsigned long long)(tile * heads + h) * KS + ks) * 32u + lane] = v;
    }
}

// Tensor-core index scores for a tile of queries. A block is 16 tokens (blockIdx.y, counted from
// t0, a multiple of 16) by 128 rows (blockIdx.x); each warp takes 32 rows. Per head the 16 x 32
// products come from m16n8k16 mma over idx_dim, then relu, the head weight, and a running sum.
// Entries at or past a token's visible row count are junk (the selection never reads them); with
// use_cand rows outside the token's candidate blocks are -inf. scores [Tq][stride] (stride even).
// launch: grid (ceil(R / 128), ceil(Tq / 16)), block 128. idx_dim a multiple of 16, <= 128.
extern "C" __global__ void __launch_bounds__(128) ds41_index_scores_tc(const uint4* iqa, const float* wh,
        const __half* ik, const int* cand, float* scores,
        unsigned heads, unsigned idx_dim, unsigned scale_b, unsigned stride, unsigned R, unsigned n_tok,
        unsigned t0, unsigned n_cand, unsigned cblock, unsigned use_cand, unsigned cur) {
    const unsigned lane = threadIdx.x & 31u, w = threadIdx.x >> 5;
    const unsigned g = lane >> 2, c2 = (lane & 3u) * 2u;
    const unsigned KS = idx_dim / 16u;
    const unsigned tile = (t0 >> 4) + blockIdx.y;
    const unsigned row0 = blockIdx.x * 128u + w * 32u;
    if (row0 >= R) return;
    // B fragments of this warp's 32 rows
    unsigned bf[4][8][2];
    for (int nt = 0; nt < 4; ++nt) {
        unsigned j = min(row0 + nt * 8u + g, R - 1u);
        const __half* kr = ik + (unsigned long long)j * idx_dim;
        for (int ks = 0; ks < 8; ++ks) {
            if ((unsigned)ks < KS) {
                bf[nt][ks][0] = *(const unsigned*)(kr + ks * 16 + c2);
                bf[nt][ks][1] = *(const unsigned*)(kr + ks * 16 + 8 + c2);
            }
        }
    }
    const unsigned tk0 = min(t0 + blockIdx.y * 16u + g, n_tok - 1u), tk1 = min(t0 + blockIdx.y * 16u + g + 8u, n_tok - 1u);
    const float scale = ds41_f(scale_b);
    float tot[4][4];
    for (int i = 0; i < 4; ++i) { tot[i][0] = tot[i][1] = tot[i][2] = tot[i][3] = 0.0f; }
    for (unsigned h = 0; h < heads; ++h) {
        const float w0 = wh[(unsigned long long)tk0 * heads + h] * scale, w1 = wh[(unsigned long long)tk1 * heads + h] * scale;
        float c[4][4];
        for (int i = 0; i < 4; ++i) { c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f; }
        for (int ks = 0; ks < 8; ++ks) {
            if ((unsigned)ks < KS) {
                uint4 av = iqa[((unsigned long long)(tile * heads + h) * KS + ks) * 32u + lane];
                unsigned a[4] = {av.x, av.y, av.z, av.w};
                for (int nt = 0; nt < 4; ++nt) ds41_mma(c[nt], a, bf[nt][ks][0], bf[nt][ks][1]);
            }
        }
        for (int nt = 0; nt < 4; ++nt) {
            tot[nt][0] += fmaxf(c[nt][0], 0.0f) * w0; tot[nt][1] += fmaxf(c[nt][1], 0.0f) * w0;
            tot[nt][2] += fmaxf(c[nt][2], 0.0f) * w1; tot[nt][3] += fmaxf(c[nt][3], 0.0f) * w1;
        }
    }
    for (int hh = 0; hh < 2; ++hh) {
        const unsigned lt = blockIdx.y * 16u + g + hh * 8u;       // token within the tile of queries
        if (lt >= cur) continue;
        const unsigned tt = t0 + lt;
        const int* cl = cand + (unsigned long long)tt * n_cand;
        for (int nt = 0; nt < 4; ++nt) {
            for (int e = 0; e < 2; ++e) {
                const unsigned j = row0 + nt * 8u + c2 + e;
                if (j >= R) continue;
                float v = tot[nt][hh * 2 + e];
                if (use_cand) {
                    int want = (int)(j / cblock);
                    unsigned lo = 0u, hi = n_cand;
                    while (lo < hi) {
                        unsigned mid = (lo + hi) >> 1;
                        int cc = cl[mid]; if (cc < 0) cc = 0x7fffffff;
                        if (cc < want) lo = mid + 1u; else hi = mid;
                    }
                    if (!(lo < n_cand && cl[lo] == want)) v = -INFINITY;
                }
                scores[(unsigned long long)lt * stride + j] = v;
            }
        }
    }
}
"#;

pub const NAMES: &[&str] = &[
    "ds41_rope_tail", "ds41_rmsnorm_rows", "ds41_matvec", "ds41_copy_f32", "ds41_ring_store",
    "ds41_attn", "ds41_compress", "ds41_index_scores", "ds41_topk", "ds41_pool_blocks",
    "ds41_mask_blocks", "ds41_topk_rows", "ds41_attn_tc", "ds41_attn_merge", "ds41_ring_store_q8",
    "ds41_regroup", "ds41_index_scores_b", "ds41_pool_blocks_b", "ds41_iq_frag", "ds41_index_scores_tc",
];
